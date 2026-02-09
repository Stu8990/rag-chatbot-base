"""MessageProvider interface for messaging platforms (WhatsApp, SMS, etc.)."""

from abc import ABC, abstractmethod

from ..models.message import ChatMessage


class MessageProvider(ABC):
    """
    Abstract interface for messaging providers.

    Implementations:
        - TwilioMessageProvider: Uses Twilio API for WhatsApp/SMS

    Example:
        provider = TwilioMessageProvider(account_sid="...", auth_token="...")
        provider.send_message(to="+1234567890", message="Hello!")
    """

    @abstractmethod
    def send_message(self, to: str, message: str) -> bool:
        """
        Send a message to a recipient.

        Args:
            to: Recipient identifier (phone number, etc.)
            message: Message text to send

        Returns:
            True if message was sent successfully

        Raises:
            WebhookError: If sending fails
        """
        pass

    @abstractmethod
    def parse_incoming(self, payload: dict) -> ChatMessage | None:
        """
        Parse incoming webhook payload into a ChatMessage.

        Args:
            payload: Raw webhook payload

        Returns:
            Parsed ChatMessage or None if invalid

        Raises:
            WebhookError: If parsing fails
        """
        pass

    @abstractmethod
    def validate_signature(self, payload: bytes, signature: str) -> bool:
        """
        Validate webhook signature for security.

        Args:
            payload: Raw request body
            signature: Signature header value

        Returns:
            True if signature is valid
        """
        pass

    @abstractmethod
    def format_response(self, message: str) -> str:
        """
        Format a message for the platform (handle character limits, etc.).

        Args:
            message: Raw message text

        Returns:
            Formatted message ready for sending
        """
        pass
