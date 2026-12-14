-- ANLI knowledge-base table (#34386 nightly shape). {db} is replaced by the runner.
CREATE DATABASE IF NOT EXISTS {db};
DROP TABLE IF EXISTS {db}.ca_comprehensive_dataset;
CREATE TABLE {db}.ca_comprehensive_dataset (
  md5_id varchar(255) NOT NULL,
  question text DEFAULT NULL,
  answer json DEFAULT NULL,
  source_type varchar(255) DEFAULT NULL,
  content_type varchar(255) DEFAULT NULL,
  keyword varchar(255) DEFAULT NULL,
  question_vector vecf32(1024) DEFAULT NULL,
  allow_access varchar(511) DEFAULT NULL,
  allow_identities varchar(512) DEFAULT NULL,
  delete_flag int DEFAULT NULL,
  created_at timestamp DEFAULT current_timestamp(),
  updated_at timestamp DEFAULT current_timestamp() ON UPDATE current_timestamp(),
  PRIMARY KEY (md5_id),
  KEY idx_comprehensive_allow_access (allow_access),
  KEY idx_comprehensive_allow_identities (allow_identities),
  KEY idx_comprehensive_content_type (content_type)
);
