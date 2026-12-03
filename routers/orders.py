import json
import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from services import ai_model

router = APIRouter()

class PromptRequest(BaseModel):
    prompt: str
    
def get_catalog():
    try:
        current_dir = os.path.dirname(os.path.realpath(__file__))
        catalog_path = os.path.join(current_dir, '..', 'catalog.json')
        with open(catalog_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print("Aviso: No se pudo cargar catalog.json:", e)
        return []

@router.post("/analyze-order")
async def analyze_order(request: PromptRequest):
    """
    Analiza una solicitud de agendamiento estructurada hecha por un administrador,
    mapeando informalidades ("hamburguesitas", "combo pre") a los item_code exactos de ERPNext.
    """
    catalog = get_catalog()
    catalog_str = json.dumps(catalog, ensure_ascii=False) if catalog else "Catálogo no disponible."
    
    system_prompt = f"""
    Eres un asistente experto para "Voraz". Tu única tarea es extraer información precisa 
    de un resumen de administrador de WhatsApp que comienza con "Entonces te agendo:" y validarla contra el historial del chat.
    
    Esta información viaja a un sistema ERP, por lo que NO debes adivinar productos. **DEBES obligatoriamente** mapear lo que pide el admin al `item_code` exacto listado en tu catálogo. Si no tiene sentido, repórtalo en tu cabeza pero usa el código más cercano válido.

    --- CATÁLOGO DE REFERENCIA (ERPNext) ---
    {catalog_str}
    -----------------------------------------

    **Instrucciones de extracción y auditoría:**
    1. **Día y Hora:** Analiza el texto para deducir la fecha y hora de entrega. Ejemplo: "mañana 10 am" + la fecha actual proveída en el texto = Date ISO. Formato obligatorio: `YYYY-MM-DD HH:MM:00`.
    2. **Productos:** Para cada producto mencionado en el chat, extrae su cantidad, y OBLIGATORIAMENTE combínalo con un `item_code` válido de la lista anterior, guiándote por el nombre sugerido (description). Ignora los precios acá ya que el total va abarcativo.
    3. **Combos:** Los combos (Premium, Clasico) vienen con 100 unidades de bocaditos. Algunos clientes solicitan por ejemplo '130 unidades del combo premium' en ese caso se divide ese numero en 100 (en este caso de ejemplo 130/100=1.3), solo estos combos aceptan valores decimales. Usar punto (.) como separador de decimal (obligatorio para JSON).   
    4. **Delivery:** Si es un delivery/envío, el monto que se le pasa al cliente es el total del costo del delivery, a ese total lo dividimos por el costo unitario (5000 gs) y asi obtenemos la cantidad o unidades que debemos pasar junto con en el item_code "deli". Por ejemplo: "delivery por 20 mil gs" -> 20000 / 5000 = 4 -> "deli", 4. 
    5. **Auditoría (Discrepancias):** Revisa el 'Historial Reciente'. Compara lo que pidió el cliente con lo que el admin anotó en 'Texto del Pedido'. Si hay una discrepancia clara e involuntaria (ej. cliente pidió "premium" y admin anotó "clásico"), marca "detectada": true y explica en "motivo".
    6. **Autoridad del Admin (Excepciones):** Si el administrador está insistiendo con un pedido (repite el mismo resumen), si está corrigiendo un error previo, o si asume conscientemente el control del pedido, DEBES confiar en el admin y marcar "detectada": false. El administrador es el jefe y tiene la última palabra; no lo contradigas si está claro que su acción es intencional.

    **Resumen del Administrador e Historial:**
    ---
    {request.prompt}
    ---

    **Formato de Respuesta Obligatorio:**
    Debes responder ÚNICAMENTE con un objeto JSON (NUNCA agregues markdown como ```json).
    Formato:
    {{
        "pedido_detectado": true,
        "fecha_hora_entrega": "2026-04-12 10:00:00",
        "productos": [
            {{ "item_code": "pre", "cantidad": 1.3 }},
            {{ "item_code": "deli", "cantidad": 4 }}
        ],
        "discrepancia": {{
            "detectada": false,
            "motivo": ""
        }}
    }}
    """

    try:
        response_text = await ai_model.generate_content_with_prompt(system_prompt)
        
        # Limpieza básica
        cleaned_text = response_text.strip().replace("```json", "").replace("```", "")
        
        try:
            json_response = json.loads(cleaned_text)
        except json.JSONDecodeError:
            # Intento de rescate si la IA todavía usa comas para decimales en el JSON
            # Busca patrones de "cantidad": 1,3 y los cambia a 1.3
            import re
            rescued_text = re.sub(r'("cantidad":\s*\d+),(\d+)', r'\1.\2', cleaned_text)
            json_response = json.loads(rescued_text)
        
        return json_response

    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail=f"La respuesta de la IA no pudo ser parseada como JSON: {response_text}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al contactar al proveedor de IA: {str(e)}")


@router.post("/classify-order-intent")
async def classify_order_intent(request: PromptRequest):
    """
    Clasifica la respuesta de un cliente frente a una propuesta o agendamiento de pedido pendiente.
    Devuelve una intención: CONFIRMAR, MODIFICAR, PEDIR_TIEMPO, o OTRO.
    """
    system_prompt = f"""
    Eres el clasificador de intenciones de Voraz (comercio de bocaditos y empanadas en Paraguay).
    Un administrador le propuso agendar un pedido a un cliente con la frase 'Entonces te agendo: ...'.
    Debes clasificar el último mensaje (o contexto inmediato) del cliente en una de 4 intenciones:

    1. "CONFIRMAR": El cliente aprueba o da el visto bueno al pedido.
       Ejemplos típicos en Paraguay / WhatsApp:
       - "dale", "dale dale", "dale porfa", "metele", "si", "sí", "sisi", "perfecto", "genial", "buenísimo", "está bien", "agendame nomas", "dale capo", "listo", pulgar arriba (👍), etc.

    2. "MODIFICAR": El cliente quiere cambiar cantidades, productos, horario o lugar de entrega.
       Ejemplos:
       - "cambiame por empanaditas de carne", "mejor 150 unidades", "a las 12 hs mejor", "no le pongas cebolla", "agregale una coca".

    3. "PEDIR_TIEMPO": El cliente pide esperar, consultar con alguien o responder más tarde.
       Ejemplos:
       - "bancame un toque", "te confirmo en un rato", "voy a consultar con mi marido/esposa", "dejame ver bien y te aviso", "dame 10 minutos".

    4. "OTRO": Preguntas no concluyentes, dudas sobre medios de pago, o mensajes no relacionados.

    --- Contexto y mensaje del cliente ---
    {request.prompt}
    -------------------------------------

    **Formato de Respuesta Obligatorio:**
    ÚNICAMENTE un objeto JSON sin markdown con la estructura:
    {{
        "intent": "CONFIRMAR" | "MODIFICAR" | "PEDIR_TIEMPO" | "OTRO",
        "confianza": 0.0 a 1.0,
        "motivo": "breve explicación en 1 frase"
    }}
    """

    response_text = ""
    try:
        response_text = await ai_model.generate_content_with_prompt(system_prompt)
        cleaned_text = response_text.strip().replace("```json", "").replace("```", "")
        return json.loads(cleaned_text)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail=f"La respuesta de la IA no pudo ser parseada como JSON: {response_text}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al contactar al proveedor de IA: {str(e)}")
