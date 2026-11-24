CREATE DATABASE IF NOT EXISTS medicare_ai;
USE medicare_ai;

CREATE TABLE IF NOT EXISTS diabetes_patients (
    id INT AUTO_INCREMENT PRIMARY KEY,
    pregnancies INT,
    glucose DOUBLE,
    blood_pressure DOUBLE,
    skin_thickness DOUBLE,
    insulin DOUBLE,
    bmi DOUBLE,
    pedigree_function DOUBLE,
    age INT,
    outcome TINYINT
);

-- Sample analytical queries:
SELECT COUNT(*) AS records_total FROM diabetes_patients;

SELECT outcome, COUNT(*) AS records_in_class
FROM diabetes_patients
GROUP BY outcome;

SELECT outcome, AVG(glucose) AS avg_glucose, AVG(bmi) AS avg_bmi, AVG(age) AS avg_age
FROM diabetes_patients
GROUP BY outcome;

SELECT age, COUNT(*) AS patient_count
FROM diabetes_patients
GROUP BY age
ORDER BY age;
