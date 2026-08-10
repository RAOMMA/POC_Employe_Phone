from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from routers import detectionRoutes

app = FastAPI()
origins = ['*']
app.add_middleware(CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(detectionRoutes.router)


@app.get("/")
async def root():
    return {"message": "phone usage detection api running"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
