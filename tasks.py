from celery import Celery
from celery.schedules import crontab
from augment_data import augment_and_save
from retrain import retrain_and_evaluate
import os

# Configure Celery to use a local specific folder for message brokering if Redis is not available,
# but usually Redis is standard. I'll stick to a standard configuration for demonstration.
# Assuming Redis is running on localhost:6379
app = Celery('tasks', broker='redis://localhost:6379/0', backend='redis://localhost:6379/0')

@app.task
def automated_retraining_pipeline():
    print("Starting automated retraining pipeline...")
    
    # Step 1: Augment Data (Simulating creating new data or using existing new data)
    try:
        print("Running Augmentation...")
        augment_and_save()
    except Exception as e:
        print(f"Augmentation failed: {e}")
        return "Failed at Augmentation"

    # Step 2: Retrain Models
    try:
        print("Running Retraining...")
        retrain_and_evaluate()
    except Exception as e:
        print(f"Retraining failed: {e}")
        return "Failed at Retraining"
        
    return "Pipeline Completed Successfully"

# Configure Periodic Schedule (e.g., every day at midnight)
app.conf.beat_schedule = {
    'retrain-every-night': {
        'task': 'tasks.automated_retraining_pipeline',
        'schedule': crontab(hour=0, minute=0), # Run at midnight
    },
}

app.conf.timezone = 'UTC'

if __name__ == "__main__":
    app.start()
