from __future__ import annotations

from datetime import datetime

from app.models.schemas import WorkflowRequest, WorkflowResponse


class WorkflowEngine:
    def handle(self, payload: WorkflowRequest) -> WorkflowResponse:
        intent = self._detect_intent(payload.message)

        if intent == "send_email":
            recipient = payload.metadata.get("recipient", "unknown@local")
            subject = payload.metadata.get("subject", "Automated Message")
            details = (
                f"Email workflow triggered for {recipient}. "
                f"Subject: {subject}. This is a local stub action."
            )
            return WorkflowResponse(
                detected_intent=intent,
                status="queued",
                details=details,
                executed_action={
                    "type": "send_email",
                    "recipient": recipient,
                    "subject": subject,
                },
            )

        if intent == "generate_report":
            report_name = payload.metadata.get(
                "report_name",
                f"report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.txt",
            )
            details = f"Report generation workflow prepared for {report_name}."
            return WorkflowResponse(
                detected_intent=intent,
                status="completed",
                details=details,
                executed_action={
                    "type": "generate_report",
                    "report_name": report_name,
                    "summary": payload.message,
                },
            )

        return WorkflowResponse(
            detected_intent="none",
            status="ignored",
            details="No supported automation intent was detected.",
            executed_action={},
        )

    def _detect_intent(self, message: str) -> str:
        normalized = message.lower()
        if any(keyword in normalized for keyword in ("send email", "email ", "mail this")):
            return "send_email"
        if any(keyword in normalized for keyword in ("generate report", "create report", "build report")):
            return "generate_report"
        return "none"
