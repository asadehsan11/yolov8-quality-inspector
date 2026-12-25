"""Errors the app and the API know how to explain to the user."""


class AppError(Exception):
    """Base class. The message is written for the user and is safe to show."""

    status_code = 500


class ModelNotReadyError(AppError):
    status_code = 503

    def __init__(self, reason="The model has not been trained yet."):
        super().__init__(
            f"{reason} Train it with notebooks/train_colab.ipynb and copy best.pt into the "
            "models folder. No inspection was made."
        )


class InvalidImageError(AppError):
    status_code = 415

    def __init__(self):
        super().__init__("This file could not be read. Upload a JPG, PNG, BMP or WebP image.")


class ImageTooLargeError(AppError):
    status_code = 413

    def __init__(self, limit):
        super().__init__(f"This image is too large. The limit is {limit}.")


class InspectionError(AppError):
    def __init__(self):
        super().__init__("Something went wrong during the inspection. Please try again.")
