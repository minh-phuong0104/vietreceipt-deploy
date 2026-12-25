"""Docker entry point."""
from fastapi import UploadFile

from api import lifespan, process
from gateway import create_app
from src.web_result import response


def predict(file: UploadFile):
    return response(process(file))


app = create_app(predict, lifespan)
