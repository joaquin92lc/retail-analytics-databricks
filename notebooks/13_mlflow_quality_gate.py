# Databricks notebook source
# MAGIC %md
# MAGIC # 13. MLflow Quality Gate
# MAGIC
# MAGIC ## 01. INTRODUCCIÓN
# MAGIC
# MAGIC ### Objetivo
# MAGIC
# MAGIC Implementar un mecanismo automatizado de validación de modelos
# MAGIC de Machine Learning utilizando las métricas registradas en MLflow.
# MAGIC
# MAGIC ### Alcance
# MAGIC
# MAGIC - Recuperar ejecuciones reales desde MLflow Tracking.
# MAGIC - Validar el estado de ejecución del entrenamiento.
# MAGIC - Recuperar las métricas de evaluación del modelo.
# MAGIC - Aplicar la política de calidad definida en el Quality Gate.
# MAGIC - Clasificar el resultado como PASSED, REJECTED o ERROR.
# MAGIC - Preparar la futura automatización de la promoción de modelos.
# MAGIC
# MAGIC ### Consideraciones
# MAGIC
# MAGIC - No se realizará un nuevo entrenamiento del modelo.
# MAGIC - No se modificarán los modelos registrados existentes.
# MAGIC - Los umbrales iniciales de calidad son provisionales.
# MAGIC - La lógica de validación será reutilizada desde el módulo
# MAGIC   Python desarrollado en el repositorio.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 02. CONFIGURACIÓN DEL ENTORNO
# MAGIC
# MAGIC ### 02.01 Inicialización de MLflow
# MAGIC
# MAGIC Se inicializa el cliente de MLflow Tracking para consultar
# MAGIC los experimentos, ejecuciones y métricas almacenadas en Databricks.
# MAGIC
# MAGIC Se comprueba la versión de MLflow y el Tracking URI configurado
# MAGIC en el entorno de ejecución.

# COMMAND ----------

# ============================================================
# 02.01 INICIALIZACIÓN DE MLFLOW
# ============================================================

# Importación de librerías
import mlflow
from mlflow.tracking import MlflowClient

# Inicialización del cliente de MLflow Tracking
client = MlflowClient()

# ============================================================
# VALIDACIÓN DEL ENTORNO
# ============================================================

print("=" * 60)
print("CONFIGURACIÓN DEL ENTORNO MLFLOW")
print("=" * 60)

print(f"MLflow version: {mlflow.__version__}")
print(f"Tracking URI:   {mlflow.get_tracking_uri()}")

print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 03. RECUPERACIÓN DEL RUN
# MAGIC
# MAGIC ### 03.01 Recuperación de la ejecución del modelo
# MAGIC
# MAGIC Se recupera una ejecución existente de MLflow mediante
# MAGIC su identificador único (Run ID).
# MAGIC
# MAGIC El objetivo es obtener los metadatos de la ejecución
# MAGIC y comprobar su estado antes de aplicar el Quality Gate.
# MAGIC
# MAGIC Esta operación es exclusivamente de lectura y no implica
# MAGIC un nuevo entrenamiento ni modifica el modelo registrado.

# COMMAND ----------

# ============================================================
# 03.01 RECUPERACIÓN DEL RUN
# ============================================================

# Parametrización de la ejecución de MLflow
dbutils.widgets.text(
    "run_id",
    "74b2d392491b49419fb20b9f2d4eacf3",
    "MLflow Run ID"
)

RUN_ID = dbutils.widgets.get("run_id").strip()

# Recuperación del Run mediante MLflow Tracking
run = client.get_run(RUN_ID)

# ============================================================
# INFORMACIÓN DE LA EJECUCIÓN
# ============================================================

print("=" * 60)
print("INFORMACIÓN DEL RUN")
print("=" * 60)

print(f"Run ID:        {run.info.run_id}")
print(f"Run Name:      {run.info.run_name}")
print(f"Experiment ID: {run.info.experiment_id}")
print(f"Status:        {run.info.status}")
print(f"Artifact URI:  {run.info.artifact_uri}")

print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 04. VALIDACIÓN DE MÉTRICAS
# MAGIC
# MAGIC ### 04.01 Validación del estado de ejecución
# MAGIC
# MAGIC Antes de evaluar la calidad del modelo, se comprueba
# MAGIC que el entrenamiento haya finalizado correctamente.
# MAGIC
# MAGIC Esta validación evita tomar decisiones de promoción
# MAGIC utilizando métricas incompletas o provisionales.
# MAGIC
# MAGIC Únicamente se permite continuar con ejecuciones
# MAGIC cuyo estado sea FINISHED.

# COMMAND ----------

# ============================================================
# 04.01 VALIDACIÓN DEL ESTADO DEL RUN
# ============================================================

# Estado actual de la ejecución
run_status = run.info.status

# Comprobación del estado del entrenamiento
if run_status != "FINISHED":
    raise RuntimeError(
        f"El Run no puede evaluarse. Estado: {run_status}"
    )

print("=" * 60)
print("VALIDACIÓN DEL ESTADO DEL RUN")
print("=" * 60)

print(f"Run Status: {run_status}")
print("OK - Ejecución válida para evaluación")

print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 04.02 Recuperación de las métricas de evaluación
# MAGIC
# MAGIC Se recuperan las métricas registradas en MLflow
# MAGIC correspondientes al conjunto de Test:
# MAGIC
# MAGIC - MAE: error absoluto medio.
# MAGIC - RMSE: raíz del error cuadrático medio.
# MAGIC - WAPE: error porcentual absoluto ponderado.
# MAGIC
# MAGIC Estas métricas permitirán evaluar la calidad del modelo
# MAGIC sin necesidad de ejecutar nuevamente el entrenamiento.
# MAGIC
# MAGIC Los valores se recuperan dinámicamente desde MLflow,
# MAGIC evitando introducir métricas de forma manual.

# COMMAND ----------

# ============================================================
# 04.02 RECUPERACIÓN DE LAS MÉTRICAS DE EVALUACIÓN
# ============================================================

# Recuperación del diccionario de métricas de MLflow
metrics = run.data.metrics

# Extracción de las métricas del conjunto Test
test_mae = metrics.get("test_mae")
test_rmse = metrics.get("test_rmse")
test_wape = metrics.get("test_wape")

# ============================================================
# VISUALIZACIÓN DE LAS MÉTRICAS
# ============================================================

print("=" * 60)
print("MÉTRICAS DE EVALUACIÓN - TEST")
print("=" * 60)

print(f"MAE:  {test_mae}")
print(f"RMSE: {test_rmse}")
print(f"WAPE: {test_wape}")

print("=" * 60)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 05. INTEGRACIÓN DEL QUALITY GATE
# MAGIC
# MAGIC ### 05.01 Importación de los módulos de validación
# MAGIC
# MAGIC Se incorporan los módulos Python desplegados mediante
# MAGIC Databricks Asset Bundles en el entorno de desarrollo.
# MAGIC
# MAGIC La lógica de validación se mantiene separada del notebook,
# MAGIC favoreciendo los siguientes principios:
# MAGIC
# MAGIC - Modularidad.
# MAGIC - Reutilización de código.
# MAGIC - Separación de responsabilidades.
# MAGIC - Mantenibilidad.
# MAGIC - Testabilidad.
# MAGIC
# MAGIC El notebook actúa como orquestador del proceso,
# MAGIC sin duplicar la lógica de negocio implementada en src.

# COMMAND ----------

# ============================================================
# 05.01 IMPORTACIÓN DE LOS MÓDULOS DEL QUALITY GATE
# ============================================================

import sys
from pathlib import Path

# Obtener dinámicamente el usuario de Databricks
current_user = spark.sql(
    "SELECT current_user()"
).first()[0]

# Ruta del proyecto desplegado en el entorno DEV
PROJECT_PATH = (
    Path("/Workspace/Users")
    / current_user
    / ".bundle"
    / "retail-analytics-databricks"
    / "dev"
    / "files"
)

# Validación de la ruta del proyecto
if not PROJECT_PATH.is_dir():
    raise FileNotFoundError(
        f"No existe la ruta: {PROJECT_PATH}"
    )

# Incorporación del proyecto al path de Python
if str(PROJECT_PATH) not in sys.path:
    sys.path.insert(0, str(PROJECT_PATH))

# Importación de los módulos reutilizables
from src.mlflow_quality_gate import evaluate_mlflow_run
from src.model_quality_gate import MAX_WAPE, MAX_RMSE

# ============================================================
# VALIDACIÓN DE LA CONFIGURACIÓN
# ============================================================

print("=" * 60)
print("CONFIGURACIÓN DEL QUALITY GATE")
print("=" * 60)

print(f"Project path: {PROJECT_PATH}")
print(f"MAX WAPE:     {MAX_WAPE}%")
print(f"MAX RMSE:     {MAX_RMSE}")
print("OK - Módulos importados correctamente")

print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 05.02 Ejecución del Quality Gate
# MAGIC
# MAGIC Se ejecuta el mecanismo de validación automatizada
# MAGIC sobre una ejecución real registrada en MLflow.
# MAGIC
# MAGIC El módulo recupera las métricas del modelo mediante
# MAGIC su Run ID y aplica los umbrales de calidad definidos.
# MAGIC
# MAGIC Posibles resultados:
# MAGIC
# MAGIC - PASSED: el modelo cumple los criterios de calidad.
# MAGIC - REJECTED: el modelo incumple los criterios de calidad.
# MAGIC - ERROR: no ha sido posible completar la evaluación.
# MAGIC
# MAGIC Esta operación no modifica el modelo registrado
# MAGIC ni ejecuta ninguna acción de promoción.

# COMMAND ----------

# ============================================================
# 05.02 EJECUCIÓN DEL QUALITY GATE
# ============================================================

# Evaluación del modelo mediante su Run ID
quality_result = evaluate_mlflow_run(
    run_id=RUN_ID,
    client=client
)

# Extracción del resultado de la evaluación
quality_status = quality_result["status"]
quality_reason = quality_result["reason"]

# ============================================================
# RESULTADO DE LA EVALUACIÓN
# ============================================================

print("=" * 60)
print("RESULTADO DEL MLFLOW QUALITY GATE")
print("=" * 60)

print(f"Run ID: {RUN_ID}")
print(f"Status: {quality_status}")
print(f"Reason: {quality_reason}")

print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 06. Resultados de la evaluación
# MAGIC
# MAGIC Los siguientes resultados corresponden a la validación
# MAGIC histórica realizada el 28/11/2026 sobre el Run original.
# MAGIC
# MAGIC Los resultados de nuevas ejecuciones pueden variar
# MAGIC en función del Run ID seleccionado.
# MAGIC
# MAGIC | Métrica | Valor obtenido | Umbral máximo | Resultado |
# MAGIC |---|---:|---:|---|
# MAGIC | WAPE | 35.77 % | 20.00 % | REJECTED |
# MAGIC | RMSE | 2710.35 | 2500.00 | REJECTED |
# MAGIC
# MAGIC **Resultado global: REJECTED**
# MAGIC
# MAGIC El mecanismo de evaluación identifica y comunica
# MAGIC simultáneamente todos los incumplimientos de calidad.
# MAGIC
# MAGIC La ejecución confirma que el módulo funciona correctamente
# MAGIC con métricas reales recuperadas desde MLflow.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 07. Conclusiones y próximos pasos
# MAGIC
# MAGIC ### Logros alcanzados
# MAGIC
# MAGIC - Implementación de un Quality Gate reutilizable.
# MAGIC - Integración con MLflow Tracking.
# MAGIC - Desarrollo mediante TDD.
# MAGIC - Validación mediante 17 pruebas automatizadas.
# MAGIC - Control de versiones mediante Git y GitHub.
# MAGIC - Despliegue mediante Databricks Asset Bundles.
# MAGIC - Validación con métricas reales en el entorno DEV.
# MAGIC - Identificación simultánea de incumplimientos de calidad.
# MAGIC
# MAGIC ### Próximos pasos
# MAGIC
# MAGIC - Centralizar la validación del estado de las ejecuciones.
# MAGIC - Justificar los umbrales mediante el baseline.
# MAGIC - Parametrizar la política de calidad.
# MAGIC - Integrar el Quality Gate en un pipeline MLOps.
# MAGIC - Automatizar la decisión de promoción del modelo.
# MAGIC
# MAGIC ### Limitaciones actuales
# MAGIC
# MAGIC Los umbrales de calidad son provisionales.
# MAGIC
# MAGIC El Quality Gate evalúa el modelo, pero todavía no
# MAGIC controla automáticamente su promoción en Model Registry.

# COMMAND ----------

