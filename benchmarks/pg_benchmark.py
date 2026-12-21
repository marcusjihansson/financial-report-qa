"""Disposable rootless Podman instance. Never connects to an application's database."""

import os
import secrets
import subprocess
from contextlib import contextmanager
from importlib.metadata import version
from time import perf_counter

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

IMAGE = "docker.io/pgvector/pgvector@sha256:2017da03379b27508603c44e9041a082ef53ef711fed614ccd5044eaf9df6e31"
SQL = "SELECT id, embedding <#> %b AS distance FROM docs ORDER BY distance LIMIT %s"


def podman(*args, timeout=60, **kwargs):
    return subprocess.check_output(["podman", *args], text=True, timeout=timeout, **kwargs).strip()


@contextmanager
def cluster():
    password = secrets.token_hex(24)
    container = podman(
        "run",
        "--detach",
        "--publish",
        "127.0.0.1::5432",
        "--env",
        "POSTGRES_PASSWORD",
        "--health-cmd",
        "pg_isready -h 127.0.0.1 -U postgres",
        "--health-interval=1s",
        "--health-retries=30",
        IMAGE,
        "postgres",
        "-c",
        "shared_buffers=256MB",
        "-c",
        "max_parallel_maintenance_workers=0",
        "-c",
        "max_parallel_workers_per_gather=0",
        env={**os.environ, "POSTGRES_PASSWORD": password},
    )
    try:
        podman("wait", "--condition=healthy", container)
        port = int(podman("port", container, "5432/tcp").rsplit(":", 1)[1])
        with psycopg.connect(
            host="127.0.0.1",
            port=port,
            user="postgres",
            dbname="postgres",
            password=password,
            autocommit=True,
            connect_timeout=10,
            sslmode="disable",
        ) as conn:
            conn.execute("CREATE EXTENSION vector")
            register_vector(conn)
            yield conn
    finally:
        podman("rm", "-f", "-v", container)


def build(conn, docs):
    conn.execute("SET maintenance_work_mem='512MB'")
    conn.execute("CREATE TABLE docs (id integer NOT NULL, embedding vector(384) NOT NULL)")
    start = perf_counter()
    with conn.cursor().copy("COPY docs FROM STDIN (FORMAT BINARY)") as copy:
        copy.set_types(["int4", "vector"])
        for i, vector in enumerate(docs):
            copy.write_row((i, vector))
    load = perf_counter() - start
    start = perf_counter()
    conn.execute(
        "CREATE INDEX graph ON docs USING hnsw (embedding vector_ip_ops) WITH (m=16,ef_construction=64)"
    )
    elapsed = perf_counter() - start
    conn.execute("ANALYZE docs")
    table, index = conn.execute("SELECT pg_table_size('docs'),pg_relation_size('graph')").fetchone()
    return {"copy_s": load, "build_s": elapsed, "table_bytes": table, "index_bytes": index}


def measure_pg(full, queries, real):
    from libraries import EFS, quality, quality_data, timed

    with cluster() as conn:
        row = {
            "image": IMAGE,
            "psycopg": version("psycopg"),
            "pgvector_python": version("pgvector"),
            "postgres": conn.execute("SHOW server_version").fetchone()[0],
            "pgvector": conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname='vector'"
            ).fetchone()[0],
            "storage": build(conn, full.matrix),
        }

        def configure(key):
            conn.execute(f"SET hnsw.ef_search={settings[key]}")

        def search(q, k=5):
            hits = conn.execute(SQL, (q, k), binary=True, prepare=True).fetchall()
            return np.array(
                [i for i, _ in sorted(hits, key=lambda hit: (hit[1], hit[0]))], dtype=np.intp
            )

        settings = {f"hnsw_{ef}": ef for ef in EFS}
        methods = dict.fromkeys(settings, search)
        for key in methods:
            configure(key)
            for k in (5, 10):
                plan = conn.execute("EXPLAIN " + SQL, (queries[0], k)).fetchall()
                if not any("Index Scan using graph" in line for (line,) in plan):
                    raise ValueError(f"Expected HNSW index scan: {plan}")
        row["timings"] = timed(methods, queries, configure)
        if real:
            data = quality_data(full)
            row["quality"] = {}
            for key in methods:
                configure(key)
                row["quality"][key] = quality(search, data)
        return row
