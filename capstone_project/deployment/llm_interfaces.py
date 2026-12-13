# Copyright (C) 2026, M.A. Yang
#
#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.
#
#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU General Public License for details.
#
#     For further details, please see the README.md file included
#     with this software at deployment/README.md.

import os
from openai import OpenAI
import google.generativeai as genai

from common import CONNECT_TO_CHATGPT_API, DEBUG_LEVEL, CONNECT_TO_GEMINI_API, GEMINI_MODEL_NAME, GEMINI_TEMPERATURE, \
    GEMINI_TOP_P, GEMINI_TOP_K, GEMINI_MAX_TOKENS

OPENAI_CLIENT:  OpenAI = None
GEMINI_SESSION:  genai.GenerativeModel = None

def initialize_llm_apis():
  global OPENAI_CLIENT, GEMINI_SESSION
  # Connect to the ChatGPT API and Gemini API

  if CONNECT_TO_CHATGPT_API:
    OPENAI_CLIENT = OpenAI(
      api_key=os.environ.get("OPENAI_API_KEY"),
    )

    # Briefly test the connection
    response = OPENAI_CLIENT.responses.create(
      model="gpt-5.5",
      instructions="You are a math teacher assistant.",
      input="What is 2 + 2?"
    )

    if DEBUG_LEVEL > 0:
      print("OpenAI API basic test response:  %s" % response.output_text)

  if CONNECT_TO_GEMINI_API:
    if DEBUG_LEVEL > 0:
      print("About to connect to Gemini.")

    gemini_api_key = os.getenv("GEMINI_API_KEY")

    if DEBUG_LEVEL > 0:
      print("GEMINI_API_KEY is:  %s" % gemini_api_key)

    try:
      genai.configure(api_key=gemini_api_key)

      if DEBUG_LEVEL > 0:
        print("Gemini connect point 1")

      model = genai.GenerativeModel(
        model_name=GEMINI_MODEL_NAME,
        generation_config={
          "temperature": GEMINI_TEMPERATURE,
          "top_p": GEMINI_TOP_P,
          "top_k": GEMINI_TOP_K,
          "max_output_tokens": GEMINI_MAX_TOKENS,
        },
        safety_settings=[]
      )

      if DEBUG_LEVEL > 0:
        print("Gemini connect point 2")

      GEMINI_SESSION = model.start_chat(history=[])

    except Exception as e:
      print("ERROR:  Gemini got an error:  %s" % str(e))
