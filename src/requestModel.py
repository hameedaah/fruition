from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    message: str = Field(max_length=600)
    fruit: str | None = Field(default=None, max_length=80)
