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

CONNECT_TO_CHATGPT_API = True
CONNECT_TO_GEMINI_API = False
GEMINI_MODEL_NAME = "gemini-3.6-flash"
GEMINI_TEMPERATURE = 0.9
GEMINI_TOP_P = 0.95
GEMINI_TOP_K = 40
GEMINI_MAX_TOKENS = 2048
GEMINI_TIMEOUT = 30
REASONING_THRESHOLD = 0.70
ORDINARY_INTERACTIVE_MODE = 0
BATCH_MODE = 1
RUNNING_MODE = ORDINARY_INTERACTIVE_MODE
EVALUATION_ON = False
DEBUG_LEVEL = 1
VAGUE_WRONG_ANSWER = "dunno"
VAGUE_WRONG_REASONING = "dunno"
CONTROL_RUN = False

math_string_dfs = []


