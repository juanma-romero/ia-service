import os
from groq import Groq
from openai import OpenAI
from fastapi import HTTPException
from dotenv import load_dotenv

load_dotenv()

# Modelos configurables por entorno (sin tocar el código para cambiarlos)
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
OPENROUTER_MODEL = os.getenv("OPENROUTER_FALLBACK_MODEL", "qwen/qwen3.8-flash")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# Configurar la API de Groq (Principal)
client_groq = None
try:
    client_groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
except Exception as e:
    print(f"[ia-service] Error al inicializar el cliente de Groq: {e}")

# Configurar OpenRouter (Fallback) — el mismo gateway que usa el resto del stack.
# No se usa Google AI Studio: el fallback anterior (Gemini) se retiró el 2026-12-03
# tras un consumo anómalo facturado en el proyecto GCP `dashwhat`.
client_openrouter = None
try:
    _openrouter_key = os.getenv("OPEN_ROUTER_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if _openrouter_key:
        client_openrouter = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=_openrouter_key)
    else:
        print("[ia-service] OPEN_ROUTER_API_KEY no configurada: fallback de OpenRouter deshabilitado.")
except Exception as e:
    print(f"[ia-service] Error al inicializar el cliente de OpenRouter: {e}")


async def generate_content_with_prompt(prompt: str):
    # Intentar PRIMERO con Groq
    if client_groq:
        try:
            print(f"[ia-service] Consultando a Groq ({GROQ_MODEL})...")
            chat_completion = client_groq.chat.completions.create(
                messages=[
                    {"role": "user", "content": prompt}
                ],
                model=GROQ_MODEL,
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            print(f"[ia-service] Error o Timeout en Groq API: {e}. Activando fallback a OpenRouter...")

    # FALLBACK a OpenRouter
    if client_openrouter:
        try:
            print(f"[ia-service] Consultando a OpenRouter ({OPENROUTER_MODEL}) como salvavidas...")
            completion = client_openrouter.chat.completions.create(
                messages=[
                    {"role": "user", "content": prompt}
                ],
                model=OPENROUTER_MODEL,
            )
            return completion.choices[0].message.content
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Fallo masivo de IA (Groq y OpenRouter inaccesibles): {str(e)}",
            )

    raise HTTPException(
        status_code=500,
        detail="Ni Groq ni OpenRouter están inicializados para procesar la petición.",
    )
