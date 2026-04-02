from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "mlops",
    "start_date": datetime(2024, 1, 1),
}

with DAG(
    dag_id="house_price_pipeline",
    default_args=default_args,
    schedule="@daily",
    catchup=False,
    description="Pipeline MLOps pour la prédiction du prix des maisons",
) as dag:

    load_data = BashOperator(
        task_id="load_data",
        bash_command="cd src && python preprocess.py",
    )

    train_model = BashOperator(
        task_id="train_model",
        bash_command="cd src && python train.py",
    )

    evaluate_model = BashOperator(
        task_id="evaluate_model",
        bash_command="cd src && python evaluate.py",
    )

    load_data >> train_model >> evaluate_model