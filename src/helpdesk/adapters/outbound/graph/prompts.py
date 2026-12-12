from langchain_core.prompts import ChatPromptTemplate


CLASSIFY_WITH_CONTEXT_PROMPT = ChatPromptTemplate.from_template(
    "Analiza esta consulta de helpdesk y decide si puede responderse "
    "automáticamente o necesita escalado a un agente humano.\n\n"
    "CONSULTA DEL USUARIO:\n"
    "{query}\n\n"
    "INFORMACIÓN ENCONTRADA EN LA BASE DE CONOCIMIENTO:\n"
    "{rag_context}\n\n"
    "CONFIANZA DE LA BÚSQUEDA: {confidence}\n\n"
    "Criterios de decisión:\n"
    "- automatic: Si la información de la base de conocimiento responde "
    "completamente la consulta, tiene buena confianza (>0.6), y es un tema "
    "estándar o procedimiento conocido.\n"
    "- escalated: Si la información es insuficiente, la confianza es baja, "
    "es un problema complejo o único, requiere acceso a sistemas internos, "
    "o involucra decisiones de negocio.\n\n"
    "Devuelve la clasificación y una breve justificación en español (máximo 20 palabras)."
)
