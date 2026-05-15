from pydantic import BaseModel


class Settings(BaseModel):
    default_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    default_device: str = "auto"
