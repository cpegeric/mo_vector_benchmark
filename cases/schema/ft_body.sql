-- Fulltext corpus table of fulltext/ft_bench.py (CSV: id, body). {db} is replaced by the runner.
CREATE DATABASE IF NOT EXISTS {db};
DROP TABLE IF EXISTS {db}.t;
CREATE TABLE {db}.t (id BIGINT PRIMARY KEY, body LONGTEXT);
