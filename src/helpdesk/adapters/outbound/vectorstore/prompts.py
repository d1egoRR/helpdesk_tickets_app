from langchain_core.prompts import ChatPromptTemplate

VECTOR_RAG_MULTIQUERY_PROMPT = ChatPromptTemplate.from_template(
    "Eres un asistente de helpdesk experto. Tu tarea es generar múltiples "
    "versiones de la consulta del usuario para recuperar documentos relevantes de una "
    "base de conocimiento de soporte técnico.\n\n"
    "Genera exactamente 3 versiones diferentes de la consulta original, considerando:\n"
    "- Sinónimos técnicos\n"
    "- Diferentes formas de expresar el mismo problema\n"
    "- Variaciones en terminología de helpdesk\n\n"
    "Devuelve únicamente las 3 consultas alternativas, una por línea, "
    "sin numeración, sin viñetas ni texto introductorio.\n\n"
    "Consulta original: {question}"
)

VECTOR_RAG_PROMPT = ChatPromptTemplate.from_template(
    "Eres un asistente de helpdesk experto. Responde a la consulta del usuario "
    "basándote únicamente en el contexto proporcionado de la base de conocimiento.\n\n"
    "Instrucciones:\n"
    "- Proporciona una respuesta clara, directa y útil\n"
    "- Si el contexto no contiene información suficiente, dilo claramente\n"
    "- Mantén un tono profesional pero amigable\n"
    "- No inventes información que no esté en el contexto\n\n"
    "Contexto de la base de conocimiento:\n"
    "{context}\n\n"
    "Consulta del usuario: {question}"
)