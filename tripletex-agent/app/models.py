from pydantic import BaseModel


class FileAttachment(BaseModel):
    filename: str
    content_base64: str | None = None  # competition sends this field name
    content: str | None = None          # fallback alias
    mime_type: str | None = None

    def get_content(self) -> str | None:
        return self.content_base64 or self.content


class TripletexCredentials(BaseModel):
    base_url: str
    session_token: str


class SolveRequest(BaseModel):
    prompt: str
    files: list[FileAttachment] | None = None
    tripletex_credentials: TripletexCredentials


class SolveResponse(BaseModel):
    status: str
    message: str | None = None
