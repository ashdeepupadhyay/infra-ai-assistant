CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS doc_chunks (
    id            BIGSERIAL PRIMARY KEY,
    source_path   TEXT NOT NULL,
    heading       TEXT NOT NULL DEFAULT '',
    start_line    INTEGER NOT NULL,
    end_line      INTEGER NOT NULL,
    content       TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    token_est     INTEGER NOT NULL,
    embedding     vector(768) NOT NULL,
    -- 'simple' dictionary preserves exact flags, env vars, ports, and code identifiers
    -- like max_fails=3, 8443, and SEMAPHORE_DB_DIALECT=sqlite without English stemming.
    tsv           tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('simple', coalesce(source_path, '') || ' ' || coalesce(heading, '')), 'A')
        || setweight(to_tsvector('simple', coalesce(content, '')), 'B')
    ) STORED,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_doc_chunks_unique
    ON doc_chunks (source_path, start_line, end_line);

CREATE INDEX IF NOT EXISTS idx_doc_chunks_source
    ON doc_chunks (source_path);

CREATE INDEX IF NOT EXISTS idx_doc_chunks_tsv
    ON doc_chunks USING GIN (tsv);

-- HNSW cosine distance index for fast approximate nearest-neighbor vector search.
CREATE INDEX IF NOT EXISTS idx_doc_chunks_embedding_hnsw
    ON doc_chunks USING hnsw (embedding vector_cosine_ops);
