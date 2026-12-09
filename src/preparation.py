
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.retriever import LabRetriever


class PreparationEngine:

    def __init__(self, retriever=None):

        self.retriever = (
            retriever
            if retriever is not None
            else LabRetriever()
        )

        self.timezone = ZoneInfo("Asia/Kolkata")


    def generate(
        self,
        test_id,
        appointment_date,
        appointment_time
    ):

        document = self.retriever.get_test_by_id(
            test_id
        )

        if document is None:

            raise ValueError("Unsupported laboratory test.")

        appointment = datetime.fromisoformat(
            f"{appointment_date}T{appointment_time}"
        ).replace(tzinfo=self.timezone)

        fasting_required = document["fasting_required"]

        fasting_hours = document["fasting_hours"]

        fasting_start = None

        if fasting_required:

            fasting_start = (
                appointment
                - timedelta(hours=fasting_hours)
            ).isoformat()

        return {
            "test_id": test_id,
            "test_name": document["test_name"],
            "appointment_datetime": appointment.isoformat(),
            "sample_type": document["sample_type"],
            "fasting_required": fasting_required,
            "fasting_hours": fasting_hours,
            "fasting_start": fasting_start,
            "preparation_instructions":
                document["preparation_instructions"],
            "precautions": document["precautions"],
            "citation":
                self.retriever.get_source_citation(test_id),
            "disclaimer":
                self.retriever.knowledge_base["disclaimer"]
        }
