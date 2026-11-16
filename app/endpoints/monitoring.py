from fastapi import APIRouter, Response

router = APIRouter()


@router.get("/health")
def health() -> Response:
    return Response(status_code=200)
