"""FastAPI server for text generation."""

from pathlib import Path
from typing import Optional, Dict

import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .generator import StyleGenerator, generator_from_config


CONFIG_PATH = Path("configs/config.yaml")

app = FastAPI(
    title="PersonalVoice API",
    description="Privacy-first personal writing style API",
    version="1.0.0",
)

generator: Optional[StyleGenerator] = None
_config: Optional[Dict] = None


class GenerationRequest(BaseModel):
    """Request body for text generation."""

    prompt: str = Field(..., description="What you want to generate")
    temperature: float = Field(0.9, ge=0.1, le=2.0, description="Sampling temperature")
    top_p: float = Field(0.95, ge=0.1, le=1.0, description="Nucleus sampling threshold")
    max_tokens: int = Field(2048, ge=1, le=4096, description="Maximum tokens to generate")
    repetition_penalty: float = Field(1.1, ge=1.0, le=2.0, description="Repetition penalty")


class GenerationResponse(BaseModel):
    """Response body for text generation."""

    generated_text: str
    model: str
    config: Dict


def _load_config() -> Dict:
    global _config
    if _config is None:
        if not CONFIG_PATH.exists():
            raise FileNotFoundError(
                f"Config not found at {CONFIG_PATH}. "
                "Copy configs/config.example.yaml to configs/config.yaml."
            )
        with open(CONFIG_PATH, "r") as f:
            _config = yaml.safe_load(f)
    return _config


@app.on_event("startup")
async def startup_event():
    global generator
    config = _load_config()
    generator = generator_from_config(config)


@app.get("/")
async def root():
    return {
        "status": "online",
        "message": "PersonalVoice API is running",
        "version": "1.0.0",
    }


@app.post("/generate", response_model=GenerationResponse)
async def generate_text(request: GenerationRequest):
    if generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        gen_config = {
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_new_tokens": request.max_tokens,
            "repetition_penalty": request.repetition_penalty,
        }
        generated = generator.generate_from_input(request.prompt, gen_config)
        return GenerationResponse(
            generated_text=generated,
            model=generator.base_model,
            config=gen_config,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")


@app.get("/health")
async def health_check():
    return {
        "model_loaded": generator is not None,
        "status": "healthy" if generator else "initializing",
    }


def main():
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
