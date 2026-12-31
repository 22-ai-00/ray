"""Built-in platform adapters for the FreeHand messaging gateway."""
from freehand.gateway.adapters.dingtalk import DingTalkAdapter
from freehand.gateway.adapters.discord import DiscordAdapter
from freehand.gateway.adapters.email import EmailAdapter
from freehand.gateway.adapters.feishu import FeishuAdapter
from freehand.gateway.adapters.kook import KookAdapter
from freehand.gateway.adapters.local import LocalAdapter
from freehand.gateway.adapters.slack import SlackAdapter
from freehand.gateway.adapters.telegram import TelegramAdapter

__all__ = [
    "DingTalkAdapter",
    "DiscordAdapter",
    "EmailAdapter",
    "FeishuAdapter",
    "KookAdapter",
    "LocalAdapter",
    "SlackAdapter",
    "TelegramAdapter",
]
