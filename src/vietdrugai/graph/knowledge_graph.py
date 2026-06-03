from neo4j import AsyncDriver, AsyncGraphDatabase


class KnowledgeGraph:
    """Async wrapper around Neo4j connection for VN drug interaction graph."""

    def __init__(self, uri: str, user: str, password: str) -> None:
        self._driver: AsyncDriver = AsyncGraphDatabase.driver(uri, auth=(user, password))

    async def close(self) -> None:
        await self._driver.close()

    async def find_interactions(self, drug_a: str, drug_b: str) -> list[dict]:
        query = (
            "MATCH (a:Drug {inn: $a})-[r:INTERACTS_WITH]->(b:Drug {inn: $b}) "
            "RETURN r.severity AS severity, r.mechanism AS mechanism, "
            "r.advice AS advice, r.reference AS reference"
        )
        async with self._driver.session() as session:
            result = await session.run(query, a=drug_a, b=drug_b)
            return [record.data() async for record in result]
