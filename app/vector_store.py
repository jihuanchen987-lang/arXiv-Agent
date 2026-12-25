from .retrieval import embedding


class PgVectors:
    def __init__(self, dsn: str):
        import psycopg
        self.connect = psycopg.connect
        self.dsn = dsn

    def replace(self, papers, revision: str) -> None:
        with self.connect(self.dsn) as db:
            db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            db.execute("""
                CREATE TABLE IF NOT EXISTS arxiv_vectors_v1 (
                    revision text NOT NULL, paper_id text NOT NULL, features vector(384) NOT NULL,
                    PRIMARY KEY (revision, paper_id)
                )
            """)
            with db.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO arxiv_vectors_v1 VALUES (%s,%s,%s::vector)
                    ON CONFLICT (revision,paper_id) DO NOTHING
                """, ((revision, p.id, str(embedding(p.title + " " + p.abstract))) for p in papers))

    def query(self, text: str, limit: int, revision: str) -> list[str]:
        value = str(embedding(text))
        with self.connect(self.dsn) as db:
            rows = db.execute("""
                SELECT paper_id FROM arxiv_vectors_v1
                WHERE revision = %s AND features <=> %s::vector < 0.92
                ORDER BY features <=> %s::vector, paper_id LIMIT %s
            """, (revision, value, value, limit)).fetchall()
        return [row[0] for row in rows]
