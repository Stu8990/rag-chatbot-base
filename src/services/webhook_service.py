"""Webhook service for handling messaging provider callbacks."""

import logging
from typing import Optional

from src.core.exceptions import WebhookError
from src.core.interfaces.message_provider import MessageProvider
from src.core.models.message import ChatMessage
from src.services.chat_service import ChatService

logger = logging.getLogger(__name__)


class WebhookService:
    """
    Service for handling incoming webhooks from messaging providers.

    Orchestrates the flow: receive message -> process -> send response.
    Follows Single Responsibility: only webhook handling.
    """

    def __init__(
        self,
        message_provider: MessageProvider,
        chat_service: ChatService,
        validate_signatures: bool = True,
    ):
        """
        Initialize webhook service.

        Args:
            message_provider: Provider for parsing/sending messages
            chat_service: Service for generating responses
            validate_signatures: Whether to validate webhook signatures
        """
        self._message_provider = message_provider
        self._chat_service = chat_service
        self._validate_signatures = validate_signatures

    def handle_webhook(
        self,
        payload: dict,
        raw_body: Optional[bytes] = None,
        signature: Optional[str] = None,
    ) -> bool:
        """
        Handle an incoming webhook request.

        Args:
            payload: Parsed webhook payload (dict)
            raw_body: Raw request body for signature validation
            signature: Webhook signature header value

        Returns:
            True if message was processed successfully

        Raises:
            WebhookError: If validation fails or processing errors
        """
        # Validate signature if enabled
        if self._validate_signatures and raw_body and signature:
            if not self._message_provider.validate_signature(raw_body, signature):
                logger.warning("Invalid webhook signature")
                raise WebhookError("Invalid signature")

        # Parse incoming message
        message = self._message_provider.parse_incoming(payload)

        if message is None:
            logger.debug("No message to process in webhook payload")
            return False

        # Get sender ID for response
        sender_id = self._message_provider.get_sender_id(payload)

        if not sender_id:
            logger.warning("Could not extract sender ID from payload")
            raise WebhookError("Missing sender ID")

        # Process message and generate response
        try:
            response = self._chat_service.chat(
                message=message.content,
                user_id=sender_id,
            )

            # Send response back
            self._message_provider.send_message(
                to=sender_id,
                message=response.message,
            )

            logger.info(f"Processed webhook for sender: {sender_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to process webhook: {e}")
            raise WebhookError(f"Processing failed: {e}")

    def handle_status_callback(self, payload: dict) -> dict:
        """
        Handle message status callbacks (delivered, read, etc.).

        Args:
            payload: Status callback payload

        Returns:
            Status information dict
        """
        # Extract status information
        message_sid = payload.get("MessageSid", "")
        status = payload.get("MessageStatus", payload.get("SmsStatus", "unknown"))

        logger.info(f"Message {message_sid} status: {status}")

        return {
            "message_sid": message_sid,
            "status": status,
            "acknowledged": True,
        }
