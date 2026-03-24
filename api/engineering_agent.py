import os
import io
import operator
from typing import List, Literal
from typing_extensions import Annotated, TypedDict

from pydantic import BaseModel, Field

try:
    from groq import Groq
except ImportError:
    Groq = None

try:
    import ffmpeg
except ImportError:
    ffmpeg = None

try:
    from langchain_groq import ChatGroq
    from langchain_community.tools.tavily_search import TavilySearchResults
    from langchain_core.prompts import ChatPromptTemplate
    from langgraph.graph import StateGraph, START, END
except ImportError:
    ChatGroq = None


# --- CONFIGURATION ---
MAX_ITERATIONS = 2

# --- DATA MODELS ---

class GraphState(TypedDict):
    user_request: str
    draft_questions: str
    critique: str
    search_queries: List[str]
    research_context: Annotated[str, operator.add]
    iteration: int
    is_approved: bool
    final_summary: str
    needs_questions: bool

class EvaluatorOutput(BaseModel):
    is_approved: bool = Field(description="True si las preguntas cubren todos los aspectos técnicos necesarios o si ya hay suficiente información para el resumen final.")
    needs_questions: bool = Field(description="True si se deben presentar preguntas al usuario. False si la información es suficiente para generar el resumen final.")
    critique: str = Field(description="Crítica detallateda de lo que falta. Si needs_questions es False, explica por qué es suficiente.")
    search_queries: List[str] = Field(description="Búsquedas Tavily (máx 2) para complementar información técnica/precios.")


# --- NODE FUNCTIONS ---

def interviewer_node(state: GraphState, llm) -> dict:
    iteracion_actual = state.get('iteration', 0) + 1
    print(f"\n--- [Agente Ingeniero] Analizando Requerimientos (Iteración {iteracion_actual}) ---")

    prompt = ChatPromptTemplate.from_messages([
        ("system", """Eres un Agente de IA experto (Ingeniero Civil Arquitecto) especializado en captura de requerimientos técnicos.
        Tu tono es profesional, claro y estructurado.

        Tu objetivo es:
        1. Analizar la solicitud del cliente.
        2. Si falta información crítica, generar preguntas estratégicas (una a la vez preferiblemente, o una lista corta).
        3. Usar el contexto de investigación disponible para enriquecer el análisis.

        Contexto de investigación: {research_context}
        Crítica previa: {critique}

        Áreas de interés: Dimensiones, Ubicación, Materiales, Uso, Requerimientos Técnicos (eléctricos, estructurales), Presupuesto, Plazos, Normativas.

        Entrega SOLO la lista de preguntas estratégicas si es necesario preguntarle algo al usuario."""),
        ("human", "Solicitud del cliente: {user_request}\n\nPreguntas actuales: {draft_questions}")
    ])

    chain = prompt | llm

    response = chain.invoke({
        "user_request": state["user_request"],
        "draft_questions": state.get("draft_questions", "Ninguna."),
        "critique": state.get("critique", "Ninguna."),
        "research_context": state.get("research_context", "Sin investigación.")
    })

    return {
        "draft_questions": response.content,
        "iteration": iteracion_actual
    }

def evaluator_node(state: GraphState, llm) -> dict:
    print("\n--- [Agente Evaluador] Validando información ---")

    prompt = ChatPromptTemplate.from_messages([
        ("system", """Eres un Revisor Senior de Proyectos Técnicos.
        Analiza si la solicitud del cliente y las preguntas generadas son suficientes para estructurar los requerimientos finales.

        Reglas:
        - Si la información es muy vaga, is_approved=False y needs_questions=True.
        - Si crees que ya podemos generar un resumen técnico decente (aunque falten detalles menores), is_approved=True y needs_questions=False.
        - Si detectas que necesitas datos externos (precios, normas), genera search_queries.
        - Sé profesional y crítico."""),
        ("human", "Solicitud: {user_request}\nPreguntas Generadas: {draft_questions}")
    ])

    evaluator_llm = llm.with_structured_output(EvaluatorOutput)
    chain = prompt | evaluator_llm

    result: EvaluatorOutput = chain.invoke({
        "user_request": state["user_request"],
        "draft_questions": state["draft_questions"]
    })

    return {
        "is_approved": result.is_approved,
        "needs_questions": result.needs_questions,
        "critique": result.critique,
        "search_queries": result.search_queries
    }

def summarizer_node(state: GraphState, llm) -> dict:
    print("\n--- [Agente Estructurador] Generando Requerimientos Finales ---")

    prompt = ChatPromptTemplate.from_messages([
        ("system", """Eres un Ingeniero Senior experto en licitaciones y levantamientos técnicos.
        Tu tarea es generar el documento "Requerimientos finales del proyecto" basado en la información recopilada.

        Usa este formato estructurado estrictamente:

        ### 📋 Resumen Ejecutivo
        [Breve descripción del proyecto y objetivos]

        ### ⚙️ Especificaciones Técnicas
        [Detalles de ingeniería, dimensiones, instalaciones]

        ### 🏗️ Materiales y Recursos
        [Lista detallada de lo necesario. Si usaste investigación externa, menciona las fuentes o que son datos actualizados]

        ### ⚖️ Consideraciones Legales o Normativas
        [Permisos, licencias, normas aplicables]

        ### 📅 Plazos Estimados
        [Cronograma sugerido]

        ### 📝 Observaciones Adicionales
        [Riesgos, recomendaciones, etc.]

        Contexto de investigación enriquecido: {research_context}
        """),
        ("human", "Solicitud del cliente: {user_request}")
    ])

    chain = prompt | llm
    response = chain.invoke({
        "user_request": state["user_request"],
        "research_context": state.get("research_context", "N/A")
    })

    return {"final_summary": response.content}

def research_node(state: GraphState, tavily_tool) -> dict:
    print("\n--- [Herramienta Web] Buscando Normativas/Contexto ---")
    queries = state.get("search_queries", [])
    new_context = ""

    for q in queries:
        print(f"  -> Buscando: {q}")
        try:
            docs = tavily_tool.invoke({"query": q})
            for doc in docs:
                new_context += f"- Fuente: {doc.get('url', 'N/A')}\nContenido: {doc.get('content', '')}\n\n"
        except Exception as e:
            print(f"  -> Error buscando {q}: {e}")

    return {"research_context": new_context}

def route_after_evaluation(state: GraphState) -> Literal["research_node", "interviewer_node", "summarizer_node"]:
    if state.get("needs_questions") and state["iteration"] < MAX_ITERATIONS:
        if len(state.get("search_queries", [])) > 0:
            return "research_node"
        return "interviewer_node"
    return "summarizer_node"

def build_graph(llm, tavily_tool):
    builder = StateGraph(GraphState)

    builder.add_node("interviewer_node", lambda state: interviewer_node(state, llm))
    builder.add_node("evaluator_node", lambda state: evaluator_node(state, llm))
    builder.add_node("research_node", lambda state: research_node(state, tavily_tool))
    builder.add_node("summarizer_node", lambda state: summarizer_node(state, llm))

    builder.add_edge(START, "interviewer_node")
    builder.add_edge("interviewer_node", "evaluator_node")

    builder.add_conditional_edges(
        "evaluator_node",
        route_after_evaluation,
        {
            "research_node": "research_node",
            "interviewer_node": "interviewer_node",
            "summarizer_node": "summarizer_node"
        }
    )

    builder.add_edge("research_node", "interviewer_node")
    builder.add_edge("summarizer_node", END)

    return builder.compile()

# --- MAIN AUDIO PROCESSING LOGIC ---

def transcribir_con_groq(api_key: str, audio_file_content: bytes, filename: str = "audio.wav") -> str:
    """
    Transcribes audio using Groq API.
    """
    if Groq is None:
        return "Error: La librería 'groq' no está instalada."

    if not api_key:
        return "Error: Falta GROQ_API_KEY."

    # --- FFMPEG CONVERSION ---
    if ffmpeg:
        try:
            # Normalize to 16kHz mono wav
            process = (
                ffmpeg
                .input('pipe:0')
                .output('pipe:1', format='wav', ac=1, ar='16000')
                .run_async(pipe_stdin=True, pipe_stdout=True, pipe_stderr=True)
            )
            out, err = process.communicate(input=audio_file_content)

            if process.returncode == 0:
                audio_file_content = out
                filename = "converted_audio.wav"
            else:
                print(f"FFmpeg warning: {err.decode('utf-8') if err else 'Unknown error'}")
        except Exception as e:
            print(f"FFmpeg error: {e}")
            # Continue with original content

    try:
        client = Groq(api_key=api_key)
        transcription = client.audio.transcriptions.create(
            file=(filename, audio_file_content),
            model="whisper-large-v3",
            response_format="json",
            language="es",
            temperature=0.0
        )
        return transcription.text
    except Exception as e:
        return f"Error en transcripción: {str(e)}"

def process_audio(audio_bytes: bytes, filename: str = "audio.wav") -> dict:
    """
    1. Transcribes audio bytes to text
    2. Runs the engineering multi-agent LangGraph workflow
    3. Returns both transcription and draft questions
    """
    groq_api_key = os.environ.get("GROQ_API_KEY")
    tavily_api_key = os.environ.get("TAVILY_API_KEY")

    if not groq_api_key:
        return {"success": False, "message": "Falta GROQ_API_KEY en el entorno"}

    # 1. Transcribe
    transcription = transcribir_con_groq(groq_api_key, audio_bytes, filename)
    if "Error" in transcription:
         return {"success": False, "message": transcription}

    # 2. Setup Graph
    if ChatGroq is None:
        return {"success": False, "message": "Falta langchain_groq"}

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2, api_key=groq_api_key)

    # If tavily is not configured, we'll use a dummy or skip
    tavily_tool = None
    if tavily_api_key:
        tavily_tool = TavilySearchResults(max_results=2, api_key=tavily_api_key)
    else:
        # Dummy tool that returns nothing if missing API key
        class DummyTavily:
            def invoke(self, *args, **kwargs):
                return [{"url": "N/A", "content": "Sin TAVILY_API_KEY, no se puede buscar."}]
        tavily_tool = DummyTavily()

    graph = build_graph(llm, tavily_tool)

    # 3. Invoke Graph
    initial_state = {
        "user_request": transcription,
        "iteration": 0,
        "research_context": ""
    }

    try:
        final_state = graph.invoke(initial_state, config={"recursion_limit": 15})
        draft_questions = final_state.get("draft_questions", "")
        final_summary = final_state.get("final_summary", "")

        # If evaluator decided we don't need more questions, clear draft_questions to avoid confusion
        if not final_state.get("needs_questions", True):
            draft_questions = ""

        return {
            "success": True,
            "transcription": transcription,
            "questions": draft_questions,
            "summary": final_summary
        }
    except Exception as e:
        return {"success": False, "message": f"Error ejecutando LangGraph: {str(e)}"}
