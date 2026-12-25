from __future__ import annotations


class MittAIError(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: str = "mitt_ai_error",
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class UnauthorizedError(MittAIError):
    def __init__(self, message: str = "Unauthorized access.") -> None:
        super().__init__(message, code="unauthorized", status_code=403)


class ValidationDomainError(MittAIError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="validation_error", status_code=422)


class NotFoundError(MittAIError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="not_found", status_code=404)


class ConflictError(MittAIError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="conflict", status_code=409)


class ConfirmationError(MittAIError):
    def __init__(self, message: str, *, code: str = "confirmation_error") -> None:
        super().__init__(message, code=code, status_code=400)


class BudgetExceededError(MittAIError):
    def __init__(self, message: str, *, code: str = "budget_exceeded") -> None:
        super().__init__(message, code=code, status_code=429)
