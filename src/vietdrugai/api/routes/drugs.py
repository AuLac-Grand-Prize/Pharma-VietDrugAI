from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()


class Drug(BaseModel):
    id: str
    inn_name: str
    vn_brands: list[str]
    atc_code: str | None
    indications: list[str]
    contraindications: list[str]


@router.get("/drugs/{drug_id}", response_model=Drug)
async def get_drug(drug_id: str) -> Drug:
    # TODO: query DrugRepository (PostgreSQL)
    raise HTTPException(status_code=404, detail=f"Drug {drug_id} not found")
