from langchain_core.documents import Document

from helpdesk.adapters.outbound.vectorstore import ConfidenceCalculator


def test_calculate_returns_zero_for_empty_or_irrelevant_documents() -> None:
    calculator = ConfidenceCalculator()

    assert calculator.calculate("¿Cómo reseteo mi contraseña?", []) == 0.0
    assert (
        calculator.calculate(
            "¿Cómo reseteo mi contraseña?",
            [Document(page_content="   ")],
        )
        == 0.0
    )

    irrelevant_docs = [
        Document(page_content="Política de facturación y métodos de pago aceptados."),
        Document(page_content="Horarios de atención comercial en sucursales físicas."),
    ]
    assert calculator.calculate("¿Cómo reseteo mi contraseña?", irrelevant_docs) == 0.0


def test_calculate_handles_accents_punctuation_and_whole_word_matching() -> None:
    calculator = ConfidenceCalculator()

    docs = [
        Document(page_content="Guía para el reseteo de contrasena desde el perfil de usuario."),
        Document(page_content="Si olvidaste tu contraseña, usa la opción de reseteo por email."),
    ]
    high_score = calculator.calculate("¿Cómo reseteo mi contraseña?", docs)
    assert high_score >= 0.8

    false_substring_docs = [
        Document(page_content="Credenciales inválidas al iniciar sesión en el portal."),
    ]
    assert calculator.calculate("Problema de red", false_substring_docs) == 0.0


def test_calculate_avoids_overcounting_single_keyword_across_docs() -> None:
    calculator = ConfidenceCalculator()

    partial_docs = [
        Document(page_content="Error general del sistema."),
        Document(page_content="Otro error distinto de conexión."),
        Document(page_content="Registro de error interno."),
    ]
    score = calculator.calculate("error exportar factura pdf", partial_docs)
    assert 0.0 < score < 0.35


def test_calculate_returns_fallback_when_query_has_no_keywords() -> None:
    calculator = ConfidenceCalculator()

    docs = [Document(page_content="Manual general de ayuda para usuarios.")]
    assert calculator.calculate("???", docs) == 0.3
