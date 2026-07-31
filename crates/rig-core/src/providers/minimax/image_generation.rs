//! MiniMax image generation support.

use super::Client;
use crate::http_client::{self, HttpClientExt};
use crate::image_generation::{self, ImageGenerationError, ImageGenerationRequest};
use crate::json_utils::merge_inplace;
use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use serde::{Deserialize, Deserializer, de::Error as _};
use serde_json::json;

const IMAGE_GENERATION_PATH: &str = "/image_generation";

/// `image-01` image generation model.
pub const IMAGE_01: &str = "image-01";
/// `image-01-live` image generation model.
pub const IMAGE_01_LIVE: &str = "image-01-live";

/// Image payload returned by MiniMax.
#[derive(Debug, Deserialize)]
pub struct ImageGenerationData {
    /// Generated image URLs when URL response format is selected.
    #[serde(default)]
    pub image_urls: Vec<String>,
    /// Generated base64 images when base64 response format is selected.
    #[serde(default)]
    pub image_base64: Vec<String>,
}

/// Image generation result counts returned by MiniMax.
#[derive(Debug, Deserialize)]
pub struct ImageGenerationMetadata {
    /// Number of successfully generated images.
    #[serde(default, deserialize_with = "deserialize_count")]
    pub success_count: u64,
    /// Number of images rejected by content safety checks.
    #[serde(default, deserialize_with = "deserialize_count")]
    pub failed_count: u64,
}

/// MiniMax response status envelope.
#[derive(Debug, Deserialize)]
pub struct BaseResponse {
    /// Provider status code. Zero indicates success.
    pub status_code: i64,
    /// Provider status description.
    #[serde(default)]
    pub status_msg: String,
}

/// Raw MiniMax image generation response.
#[derive(Debug, Deserialize)]
pub struct ImageGenerationResponse {
    /// Generated image payloads.
    #[serde(default)]
    pub data: Option<ImageGenerationData>,
    /// Generation result counts.
    #[serde(default)]
    pub metadata: Option<ImageGenerationMetadata>,
    /// Provider status envelope.
    #[serde(default)]
    pub base_resp: Option<BaseResponse>,
}

enum ImageSource<'a> {
    Base64(&'a str),
    Url(&'a str),
}

fn deserialize_count<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Count {
        Number(u64),
        String(String),
    }

    match Count::deserialize(deserializer)? {
        Count::Number(value) => Ok(value),
        Count::String(value) => value.parse().map_err(D::Error::custom),
    }
}

impl ImageGenerationResponse {
    fn image_source(&self) -> Result<ImageSource<'_>, ImageGenerationError> {
        let data = self.data.as_ref().ok_or_else(|| {
            ImageGenerationError::ResponseError(
                "MiniMax image generation response did not include image data".into(),
            )
        })?;

        if let Some(image) = data.image_base64.first() {
            return Ok(ImageSource::Base64(image));
        }

        if let Some(image) = data.image_urls.first() {
            if image.starts_with("http://") || image.starts_with("https://") {
                return Ok(ImageSource::Url(image));
            }

            return Ok(ImageSource::Base64(image));
        }

        Err(ImageGenerationError::ResponseError(
            "MiniMax image generation response did not include image data".into(),
        ))
    }
}

/// MiniMax image generation model.
#[derive(Clone)]
pub struct ImageGenerationModel<T = reqwest::Client> {
    client: Client<T>,
    /// Name of the image generation model.
    pub model: String,
}

impl<T> ImageGenerationModel<T> {
    pub(crate) fn new(client: Client<T>, model: impl Into<String>) -> Self {
        Self {
            client,
            model: model.into(),
        }
    }
}

impl<T> image_generation::ImageGenerationModel for ImageGenerationModel<T>
where
    T: HttpClientExt + Clone + Default + std::fmt::Debug + Send + 'static,
{
    type Response = ImageGenerationResponse;

    type Client = Client<T>;

    fn make(client: &Self::Client, model: impl Into<String>) -> Self {
        Self::new(client.clone(), model)
    }

    async fn image_generation(
        &self,
        generation_request: ImageGenerationRequest,
    ) -> Result<image_generation::ImageGenerationResponse<Self::Response>, ImageGenerationError>
    {
        let body = serde_json::to_vec(&create_request_body(&self.model, generation_request))?;

        let request = self
            .client
            .post(IMAGE_GENERATION_PATH)?
            .body(body)
            .map_err(http_client::Error::from)?;

        let response = self.client.send::<_, Vec<u8>>(request).await?;
        let status = response.status();
        let response_body = response.into_body().await?;
        let response_text = String::from_utf8_lossy(&response_body).into_owned();

        if !status.is_success() {
            return Err(ImageGenerationError::from_http_response(
                status,
                response_text,
            ));
        }

        let response: ImageGenerationResponse = serde_json::from_slice(&response_body)?;

        if response
            .base_resp
            .as_ref()
            .is_some_and(|base_resp| base_resp.status_code != 0)
        {
            return Err(ImageGenerationError::from_http_response(
                status,
                response_text,
            ));
        }

        let image = match response.image_source()? {
            ImageSource::Base64(image) => decode_base64_image(image)?,
            ImageSource::Url(url) => download_image(&self.client, url).await?,
        };

        Ok(image_generation::ImageGenerationResponse { image, response })
    }
}

fn create_request_body(
    model: &str,
    generation_request: ImageGenerationRequest,
) -> serde_json::Value {
    let mut request = json!({
        "model": model,
        "prompt": generation_request.prompt,
        "width": generation_request.width,
        "height": generation_request.height,
        "response_format": "base64",
    });

    if let Some(additional_params) = generation_request.additional_params {
        merge_inplace(&mut request, additional_params);
    }

    request
}

fn decode_base64_image(image: &str) -> Result<Vec<u8>, ImageGenerationError> {
    let encoded = if image.starts_with("data:") {
        image.split_once(',').map(|(_, data)| data).ok_or_else(|| {
            ImageGenerationError::ResponseError(
                "MiniMax image generation response contained an invalid data URL".into(),
            )
        })?
    } else {
        image
    };

    BASE64_STANDARD.decode(encoded).map_err(|error| {
        ImageGenerationError::ResponseError(format!(
            "MiniMax image generation response contained invalid base64: {error}"
        ))
    })
}

async fn download_image<T>(
    client: &Client<T>,
    image_url: &str,
) -> Result<Vec<u8>, ImageGenerationError>
where
    T: HttpClientExt + Clone + Default + std::fmt::Debug + Send + 'static,
{
    let parsed_url = url::Url::parse(image_url).map_err(|error| {
        ImageGenerationError::ResponseError(format!(
            "MiniMax image generation response contained an invalid image URL: {error}"
        ))
    })?;

    if !matches!(parsed_url.scheme(), "http" | "https") {
        return Err(ImageGenerationError::ResponseError(
            "MiniMax image generation response contained an unsupported image URL".into(),
        ));
    }

    let request = http_client::Request::get(parsed_url.as_str())
        .body(http_client::NoBody)
        .map_err(http_client::Error::from)?;
    let response = client.send::<_, Vec<u8>>(request).await?;
    let status = response.status();
    let body = response.into_body().await?;

    if !status.is_success() {
        return Err(ImageGenerationError::from_http_response(
            status,
            String::from_utf8_lossy(&body),
        ));
    }

    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::image_generation::ImageGenerationClient;
    use crate::image_generation::ImageGenerationModel as _;
    use crate::test_utils::{MockHttpResponse, RecordingHttpClient, SequencedHttpClient};

    fn request() -> ImageGenerationRequest {
        ImageGenerationRequest {
            prompt: "draw a mountain lake".to_string(),
            width: 1024,
            height: 768,
            additional_params: Some(json!({
                "aspect_ratio": "4:3",
                "n": 2,
            })),
        }
    }

    fn success_response(data: serde_json::Value) -> String {
        json!({
            "data": data,
            "metadata": {
                "success_count": "1",
                "failed_count": "0",
            },
            "base_resp": {
                "status_code": 0,
                "status_msg": "success",
            },
        })
        .to_string()
    }

    #[test]
    fn image_generation_uses_regional_base_urls() {
        let global = Client::builder()
            .api_key("test-key")
            .global()
            .build()
            .expect("build global client");
        let china = Client::builder()
            .api_key("test-key")
            .china()
            .build()
            .expect("build China client");

        assert_eq!(global.base_url(), super::super::GLOBAL_API_BASE_URL);
        assert_eq!(china.base_url(), super::super::CHINA_API_BASE_URL);
    }

    #[tokio::test]
    async fn image_generation_uses_minimax_request_shape_and_decodes_base64() {
        let encoded = BASE64_STANDARD.encode(b"generated image");
        let http_client = RecordingHttpClient::new(success_response(json!({
            "image_base64": [encoded],
        })));
        let client = Client::builder()
            .api_key("test-key")
            .http_client(http_client.clone())
            .build()
            .expect("build client");
        let model = client.image_generation_model(IMAGE_01);

        let response = model
            .image_generation(request())
            .await
            .expect("image generation should succeed");

        assert_eq!(response.image, b"generated image");

        let requests = http_client.requests();
        let captured = requests.first().expect("captured request");
        assert_eq!(captured.uri, "https://api.minimax.io/v1/image_generation");

        let body: serde_json::Value =
            serde_json::from_slice(&captured.body).expect("valid request JSON");
        assert_eq!(body["model"], IMAGE_01);
        assert_eq!(body["prompt"], "draw a mountain lake");
        assert_eq!(body["width"], 1024);
        assert_eq!(body["height"], 768);
        assert_eq!(body["response_format"], "base64");
        assert_eq!(body["aspect_ratio"], "4:3");
        assert_eq!(body["n"], 2);
    }

    #[tokio::test]
    async fn image_generation_downloads_url_without_forwarding_authorization() {
        let image_url = "https://images.example.com/generated.png";
        let http_client = SequencedHttpClient::new([
            MockHttpResponse::success(success_response(json!({
                "image_urls": [image_url],
            }))),
            MockHttpResponse::success("generated image"),
        ]);
        let client = Client::builder()
            .api_key("test-key")
            .http_client(http_client.clone())
            .build()
            .expect("build client");
        let model = client.image_generation_model(IMAGE_01_LIVE);

        let response = model
            .image_generation(request())
            .await
            .expect("image generation should succeed");

        assert_eq!(response.image, b"generated image");

        let requests = http_client.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].uri, image_url);
        assert!(
            !requests[1]
                .headers
                .contains_key(http::header::AUTHORIZATION)
        );
    }

    #[tokio::test]
    async fn image_generation_preserves_provider_error_envelope() {
        let body = json!({
            "base_resp": {
                "status_code": 2013,
                "status_msg": "invalid input",
            },
        })
        .to_string();
        let http_client = RecordingHttpClient::new(body.clone());
        let client = Client::builder()
            .api_key("test-key")
            .http_client(http_client)
            .build()
            .expect("build client");
        let model = client.image_generation_model(IMAGE_01);

        let error = model
            .image_generation(request())
            .await
            .expect_err("provider error envelope should fail");

        assert_eq!(error.provider_response_status(), Some(http::StatusCode::OK));
        assert_eq!(error.provider_response_body(), Some(body.as_str()));
    }

    #[tokio::test]
    async fn image_generation_non_success_preserves_status_and_body() {
        let body = r#"{"base_resp":{"status_code":1004,"status_msg":"authentication failed"}}"#;
        let http_client =
            RecordingHttpClient::with_error_response(http::StatusCode::UNAUTHORIZED, body);
        let client = Client::builder()
            .api_key("test-key")
            .http_client(http_client)
            .build()
            .expect("build client");
        let model = client.image_generation_model(IMAGE_01);

        let error = model
            .image_generation(request())
            .await
            .expect_err("non-success response should fail");

        assert_eq!(
            error.provider_response_status(),
            Some(http::StatusCode::UNAUTHORIZED)
        );
        assert_eq!(error.provider_response_body(), Some(body));
    }
}
