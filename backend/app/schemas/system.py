from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str


class SystemInfoResponse(BaseModel):
    name: str
    version: str
