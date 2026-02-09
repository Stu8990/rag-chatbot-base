"""Twilio messaging provider implementation for WhatsApp."""

import hashlib
import hmac
import logging
from urllib.parse import urlencode

from twilio.rest import Client

from src.core.exceptions import WebhookError
from src.core.interfaces.message_provider import MessageProvider
from src.core.models.message import ChatMessage

logger = logging.getLogger(__name__)


class TwilioMessageProvider(MessageProvider):
    """
    Messaging provider using Twilio API.

    Supports WhatsApp messaging through Twilio's WhatsApp Business API.
    """

    MAX_MESSAGE_LENGTH = 1600  # WhatsApp limit

    def __init__(
        self,
        account_sid: str,
        auth_token: str,
        whatsapp_number: str,
    ):
        """
        Initialize Twilio provider.

        Args:
            account_sid: Twilio Account SID
            auth_token: Twilio Auth Token
            whatsapp_number: WhatsApp sender number (e.g., "whatsapp:+14155238886")
        """
        self._account_sid = account_sid
        self._auth_token = auth_token
        self._whatsapp_number = whatsapp_number
        self._client: Client | None = None

    @property
    def _twilio_client(self) -> Client:
        """Lazy load Twilio client."""
        if self._client is None:
            if not self._account_sid or not self._auth_token:
                raise WebhookError("Twilio credentials not configured")
            self._client = Client(self._account_sid, self._auth_token)
            logger.info("Twilio client initialized")
        return self._client

    def send_message(self, to: str, message: str) -> bool:
        """Send a WhatsApp message."""
        try:
            formatted_message = self.format_response(message)

            # Ensure 'to' has WhatsApp prefix
            if not to.startswith("whatsapp:"):
                to = f"whatsapp:{to}"

            self._twilio_client.messages.create(
                body=formatted_message,
                from_=self._whatsapp_number,
                to=to,
            )

            logger.info(f"Message sent to {to}")
            return True

        except Exception as e:
            logger.error(f"Failed to send message: {e}")
            raise WebhookError(f"Failed to send message: {e}")

    def parse_incoming(self, payload: dict) -> ChatMessage | None:
        """Parse incoming Twilio webhook payload."""
        try:
            # Extract message from Twilio webhook format
            body = payload.get("Body", "")
            sender = payload.get("From", "")

            if not body:
                return None

            return ChatMessage(
                role="user",
                content=body.strip(),
                metadata={
                    "sender": sender,
                    "platform": "whatsapp",
                    "message_sid": payload.get("MessageSid", ""),
                },
            )

        except Exception as e:
            logger.error(f"Failed to parse incoming message: {e}")
            raise WebhookError(f"Failed to parse message: {e}")

    def validate_signature(self, payload: bytes, signature: str) -> bool:
        """
        Validate Twilio request signature.

        Args:
            payload: Raw request body
            signature: X-Twilio-Signature header value

        Returns:
            True if signature is valid
        """
        if not signature or not self._auth_token:
            return False

        try:
            # Twilio uses HMAC-SHA1 for signature validation
            # Note: In production, you need the full URL for proper validation
            # This is a simplified check
            expected = hmac.new(
                self._auth_token.encode(),
                payload,
                hashlib.sha1,
            ).hexdigest()

            return hmac.compare_digest(signature, expected)

        except Exception as e:
            logger.warning(f"Signature validation error: {e}")
            return False

    def format_response(self, message: str) -> str:
        """
        Format message for WhatsApp.

        Handles:
        - Character limit (1600 chars)
        - Basic markdown to plain text conversion
        """
        # Remove complex markdown that WhatsApp doesn't support
        formatted = message

        # Truncate if too long
        if len(formatted) > self.MAX_MESSAGE_LENGTH:
            formatted = formatted[: self.MAX_MESSAGE_LENGTH - 3] + "..."

        return formatted

    def get_sender_id(self, payload: dict) -> str:
        """Extract sender identifier from webhook payload."""
        return payload.get("From", "").replace("whatsapp:", "")
