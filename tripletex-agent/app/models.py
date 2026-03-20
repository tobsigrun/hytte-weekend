from pydantic import BaseModel


class FileAttachment(BaseModel):
    filename: str
    content: str  # base64 encoded
    mime_type: str | None = None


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
