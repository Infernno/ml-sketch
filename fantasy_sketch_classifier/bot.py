"""Receive drawings from a Telegram keyboard Mini App."""

import asyncio
import base64
import os
from pathlib import Path
from urllib.parse import urlsplit

import requests
from aiogram import Bot, Dispatcher, F
from aiogram.types import KeyboardButton, Message, ReplyKeyboardMarkup, WebAppInfo

from fantasy_sketch_classifier.client import TritonClient

LABELS = {
    "sword": "Меч",
    "axe": "Топор",
    "crown": "Корона",
    "skull": "Череп",
    "castle": "Замок",
    "dragon": "Дракон",
    "key": "Ключ",
    "mushroom": "Гриб",
    "bat": "Летучая мышь",
    "campfire": "Костёр",
}


def drawing_keyboard(url: str) -> ReplyKeyboardMarkup:
    address = urlsplit(url)
    if address.scheme != "https" or not address.hostname:
        raise ValueError("Set WEBAPP_URL to the HTTPS address of the Mini App.")
    button = KeyboardButton(text="Нарисовать", web_app=WebAppInfo(url=url))
    return ReplyKeyboardMarkup(
        keyboard=[[button]], resize_keyboard=True, is_persistent=True
    )


async def reply(
    message: Message, client: TritonClient, keyboard: ReplyKeyboardMarkup
) -> None:
    if not message.web_app_data:
        await message.answer(
            "Нажми «Нарисовать», изобрази один предмет и нажми «Распознать». "
            "Попробую угадать, что это!",
            reply_markup=keyboard,
        )
        return

    try:
        pixels = base64.b64decode(message.web_app_data.data, validate=True)
    except ValueError:
        pixels = b""
    if len(pixels) != client.image_size**2 or not any(pixels):
        await message.answer("Рисунок пуст или повреждён. Попробуй ещё раз.")
        return

    try:
        label, score = await asyncio.to_thread(
            client.predict, [value / 255 for value in pixels]
        )
    except requests.RequestException:
        await message.answer("Сейчас не могу распознать рисунок. Попробуй позже.")
        return
    result = f"{LABELS.get(label, label)} · {score:.1%}".replace(".", ",")
    await message.answer(result, reply_markup=keyboard)


async def main() -> None:
    keyboard = drawing_keyboard(os.environ["WEBAPP_URL"])
    token = Path("/run/secrets/telegram_token").read_text(encoding="utf-8").strip()
    client = TritonClient("http://triton:8000")
    dispatcher = Dispatcher()
    dispatcher.message.register(reply, F.chat.type == "private")
    await dispatcher.start_polling(
        Bot(token), handle_as_tasks=False, client=client, keyboard=keyboard
    )


if __name__ == "__main__":
    asyncio.run(main())
