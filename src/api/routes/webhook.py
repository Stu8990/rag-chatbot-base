"""Webhook endpoints for messaging providers."""

import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse

from src.api.dependencies import get_webhook_service
from src.api.schemas.responses import WebhookResponse
from src.core.exceptions import WebhookError
from src.services.webhook_service import WebhookService

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/webhook/twilio")
async def twilio_webhook(
    request: Request,
    webhook_service: WebhookService = Depends(get_webhook_service),
    x_twilio_signature: str = Header(None, alias="X-Twilio-Signature"),
) -> PlainTextResponse:
    """
    Handle incoming Twilio webhook for WhatsApp messages.

    Twilio expects a 200 OK response with empty TwiML or plain text.
    """
    try:
        # Get raw body for signature validation
        raw_body = await request.body()

        # Parse form data (Twilio sends application/x-www-form-urlencoded)
        form_data = await request.form()
        payload = dict(form_data)

        # Process the webhook
        success = webhook_service.handle_webhook(
            payload=payload,
            raw_body=raw_body,
            signature=x_twilio_signature,
        )

        if success:
            logger.info("Webhook processed successfully")
        else:
            logger.debug("No message to process in webhook")

        # Twilio expects 200 OK with empty response
        return PlainTextResponse(content="", status_code=200)

    except WebhookError as e:
        logger.error(f"Webhook error: {e.message}")
        # Return 200 to prevent Twilio retries, but log the error
        return PlainTextResponse(content="", status_code=200)

    except Exception as e:
        logger.exception(f"Unexpected webhook error: {e}")
        # Still return 200 to prevent retry storms
        return PlainTextResponse(content="", status_code=200)


@router.post("/webhook/twilio/status")
async def twilio_status_callback(
    request: Request,
    webhook_service: WebhookService = Depends(get_webhook_service),
) -> WebhookResponse:
    """
    Handle Twilio message status callbacks.

    Receives delivery status updates (sent, delivered, read, failed).
    """
    try:
        form_data = await request.form()
        payload = dict(form_data)

        result = webhook_service.handle_status_callback(payload)

        return WebhookResponse(
            success=True,
            message=f"Status '{result.get('status')}' acknowledged",
        )

    except Exception as e:
        logger.exception(f"Status callback error: {e}")
        return WebhookResponse(success=False, message=str(e))
