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
from pyngrok import ngrok, conf
from flask import Flask, render_template, request, session
import threading
import logging
import numpy as np
import pandas as pd

from common import CONNECT_TO_CHATGPT_API, EVALUATION_ON, DEBUG_LEVEL, math_string_dfs
from utilities import get_text_attributes_from_problem, chatgpt_api_supplies_leading_question, \
                      student_reasoning_is_relevant_to_problem, \
                      evaluate_performance_of_chatbot_generated_text, vector_tip_distance
from next_sentence_generator import create_appropriate_next_sentence_from_previous_text
import llm_interfaces

# Note:  Python logging output is automatically
#        synchronized between Flask threads, so logging
#        statements in different user sessions
#        cannot interleave mid-line.
logging.basicConfig(
  filename="MYangMathBot.log",
  encoding="utf-8",
  filemode="a",  # "a" for append, "w" would be to rewrite/truncate
  level=logging.INFO,
  format="%(asctime)s - %(levelname)s - %(message)s"
)


os.environ["FLASK_DEBUG"] = "development"

conf.get_default().auth_token = os.getenv("NGROK_AUTHTOKEN")

app = Flask(__name__)
app.secret_key = os.environ.get("APP_SECRET_KEY")

port = 5000

def run_state_machine(math_string_dfs):
  # Open a ngrok tunnel to the HTTP server
  public_url = ngrok.connect(port).public_url
  print(" * ngrok tunnel \"{}\" -> \"http://127.0.0.1:{}\"".format(public_url, port))

  # Update any base URLs to use the public ngrok URL
  app.config["BASE_URL"] = public_url

  # Start the Flask server in a new thread
  threading.Thread(target=app.run, kwargs={"use_reloader": False}).start()

  return


@app.route('/', methods=['GET', 'POST'])
def index():
  math_chatbot_text = None
  math_chatbot_problem = ""
  math_chatbot_supplementary_text, show_next_problem_button, show_student_response = set_baseline_display_parameters()

  if request.method == 'POST':
    student_answer = request.form['student_answer']
    student_reasoning = request.form['student_reasoning']

    math_string_index = session['math_string_df_index']

    (math_chatbot_problem, math_chatbot_text) = state_machine_step(math_string_dfs[math_string_index], student_answer, student_reasoning)

    math_chatbot_supplementary_text, show_next_problem_button, show_student_response = set_baseline_display_parameters()
    if session['math_string_df_index'] >= len(math_string_dfs):
      # 4.  Say "thank you for the conversation" to the student and assure them that good elements of the math conversation
      #     have been recorded (logged) and will be passed to a human teacher for review.  Allow the student to sign off the session.
      #
      math_chatbot_supplementary_text = "Thank you for having this math conversation!  Your responses will be reviewed by human teachers to help you to improve."
      show_student_response = False
      show_next_problem_button = False

      session['state_machine_state'] = 0
      session['math_string_df_index'] = 0
      session['math_string_problem_index'] = 0
      session['initialized'] = False

      # 5.  Disconnect from the ChatGPT API.
      if CONNECT_TO_CHATGPT_API:
        llm_interfaces.OPENAI_CLIENT.close()

    elif (session['state_machine_state'] == 0
          and (session['student_tries'] >= session['retry_max_times'] or session['student_tries'] < 0)):
      math_chatbot_supplementary_text = "Please push the button to go on to the next problem."
      show_student_response = False
      show_next_problem_button = True
      session['student_tries'] = 0

    else:
      math_chatbot_supplementary_text = create_appropriate_next_sentence_from_previous_text(session['student_answer'] + ". " + session['student_reasoning'] + ". " + session['previous_student_reasoning'] + ". " + session['text_attributes_from_problem'])
      if EVALUATION_ON and math_chatbot_text.find("Clue:") != -1 and math_chatbot_supplementary_text != "":
        evaluate_model_performance(get_problem_df(math_string_dfs[math_string_index])['answer'][0], math_chatbot_supplementary_text)

  if request.method == 'GET':
    if not 'initialized' in session:
      initialize_to_login_state()

    math_string_index = session['math_string_df_index']
    math_chatbot_supplementary_text, show_next_problem_button, show_student_response = set_baseline_display_parameters()

    (math_chatbot_problem, math_chatbot_text) = state_machine_step(math_string_dfs[math_string_index], "", "")

  logging.info(
    "student_login:  %s, index():  math_chatbot_problem:  %s, math_chatbot_text:  %s, math_chatbot_supplementary_text:  %s, show_student_response:  %d, show_next_problem_button:  %d"
    % (session['student_login'], math_chatbot_problem, math_chatbot_text, math_chatbot_supplementary_text,
       show_student_response, show_next_problem_button)
  )

  return render_template("index.html", math_chatbot_text=math_chatbot_text, math_chatbot_problem=math_chatbot_problem,
                         math_chatbot_supplementary_text=math_chatbot_supplementary_text,
                         show_student_response=show_student_response, show_next_problem_button=show_next_problem_button)


@app.route('/next', methods=['POST'])
def next():
  math_string_index = session['math_string_df_index']
  session['student_tries'] = 0
  math_chatbot_supplementary_text, show_next_problem_button, show_student_response = set_baseline_display_parameters()

  (math_chatbot_problem, math_chatbot_text) = state_machine_step(math_string_dfs[math_string_index], "", "")

  logging.info(
    "student_login:  %s, next():  math_chatbot_problem:  %s, math_chatbot_text:  %s, math_chatbot_supplementary_text:  %s, show_student_response:  %d, show_next_problem_button:  %d" % (
      session['student_login'], math_chatbot_problem, math_chatbot_text, math_chatbot_supplementary_text,
      show_student_response, show_next_problem_button))
  return render_template("index.html", math_chatbot_text=math_chatbot_text, math_chatbot_problem=math_chatbot_problem,
                         math_chatbot_supplementary_text=math_chatbot_supplementary_text,
                         show_student_response=show_student_response, show_next_problem_button=show_next_problem_button)


def set_baseline_display_parameters():
  math_chatbot_supplementary_text = ""
  show_student_response = True
  show_next_problem_button = False
  return math_chatbot_supplementary_text, show_next_problem_button, show_student_response


@app.route('/reset', methods=['GET'])
def reset():
  initialize_to_login_state()

  math_string_index = 0
  math_chatbot_supplementary_text, show_next_problem_button, show_student_response = set_baseline_display_parameters()

  (math_chatbot_problem, math_chatbot_text) = state_machine_step(math_string_dfs[math_string_index], "", "")

  logging.info(
    "student_login:  %s, reset():  math_chatbot_problem:  %s, math_chatbot_text:  %s, math_chatbot_supplementary_text:  %s, show_student_response:  %d, show_next_problem_button:  %d" % (
      session['student_login'], math_chatbot_problem, math_chatbot_text, math_chatbot_supplementary_text,
      show_student_response, show_next_problem_button))
  return render_template("index.html", math_chatbot_text=math_chatbot_text, math_chatbot_problem=math_chatbot_problem,
                         math_chatbot_supplementary_text=math_chatbot_supplementary_text,
                         show_student_response=show_student_response, show_next_problem_button=show_next_problem_button)


@app.route('/login', methods=['GET', 'POST'])
def login():
  session['student_login'] = "not logged in"

  math_chatbot_supplementary_text = ""
  show_student_response = False
  show_next_problem_button = False

  if request.method == 'POST':
    student_login = request.form['student_login']
    session['student_login'] = student_login

    initialize_to_login_state()

    math_string_index = 0
    math_chatbot_supplementary_text, show_next_problem_button, show_student_response = set_baseline_display_parameters()

    (math_chatbot_problem, math_chatbot_text) = state_machine_step(math_string_dfs[math_string_index], "", "")

    logging.info(
      "student_login:  %s, login() A:  math_chatbot_problem:  %s, math_chatbot_text:  %s, math_chatbot_supplementary_text:  %s, show_student_response:  %d, show_next_problem_button:  %d" % (
        session['student_login'], math_chatbot_problem, math_chatbot_text, math_chatbot_supplementary_text,
        show_student_response, show_next_problem_button))
    return render_template("index.html", math_chatbot_text=math_chatbot_text, math_chatbot_problem=math_chatbot_problem,
                           math_chatbot_supplementary_text=math_chatbot_supplementary_text,
                           show_student_response=show_student_response,
                           show_next_problem_button=show_next_problem_button)

  if request.method == 'GET':
    initialize_to_login_state()

    math_chatbot_supplementary_text = ""
    show_student_response = False
    show_next_problem_button = False

  logging.info("student_login:  %s, login() B:  math_chatbot_problem:  , math_chatbot_text:  , math_chatbot_supplementary_text:  %s, show_student_response:  %d, show_next_problem_button:  %d, math_chatbot_login:  Login"
               % (session['student_login'], math_chatbot_supplementary_text, show_student_response, show_next_problem_button)
              )
  return render_template("index.html", math_chatbot_text="", math_chatbot_problem="",
                         math_chatbot_supplementary_text="", show_student_response=show_student_response,
                         show_next_problem_button=show_next_problem_button, math_chatbot_login="Login")


def initialize_to_login_state():
  session['state_machine_state'] = 0
  session['math_string_df_index'] = 0
  session['math_string_problem_index'] = 0
  session['student_tries'] = 0
  session['initialized'] = True


def state_machine_step(param_math_string_df, student_answer, student_reasoning):
  match (session['state_machine_state']):
    case 0:
      return request_answer_and_reasoning_0(param_math_string_df)

    case 1:
      return get_answer_and_reasoning_1(param_math_string_df, student_answer, student_reasoning)

    case _:
      return request_answer_and_reasoning_0(param_math_string_df)


def request_answer_and_reasoning_0(param_math_string_df):

  problem_df = get_problem_df(param_math_string_df)

  session['num_candidate_answers'] = int(param_math_string_df.num_candidate_answers[0])
  session['retry_max_times'] = int(param_math_string_df.retry_max_times[0])
  session['answer_already_correct'] = False
  session['previous_student_reasoning'] = ""

  session['state_machine_state'] = 1

  logging.info("student_login:  %s, state_problem_0():  math_chatbot_problem:  What is %s ?, math_chatbot_text:  " % (session['student_login'], problem_df['problem'][0]))

  instructions_text = ""
  if 'instructions' in param_math_string_df.keys():
    instructions_text = param_math_string_df.instructions[0] + " ...  "

  return instructions_text + "What is %s, and what is your reasoning?" % problem_df['problem'][0], ""


def get_answer_and_reasoning_1(param_math_string_df, student_answer, student_reasoning):

  problem_df = get_problem_df(param_math_string_df)

  session['state_machine_state'] = 1
  session['student_answer'] = student_answer
  session['student_reasoning'] = student_reasoning
  session['previous_student_reasoning'] += (student_reasoning + ".  ")
  session['text_attributes_from_problem'] = get_text_attributes_from_problem(problem_df)

  session['student_tries'] += 1

  correct_answer_from_teacher = problem_df['answer'][0]

  if DEBUG_LEVEL > 0:
    print("get_answer_and_reasoning_1():  student_answer is %s and correct_answer_from_teacher is %s" % (session['student_answer'], correct_answer_from_teacher))

  student_answer_is_correct = False

  if session['student_answer'] != correct_answer_from_teacher:
    if DEBUG_LEVEL > 0:
      print("get_answer_and_reasoning_1() B:  student_answer was *not* the same as correct_answer_from_teacher")

    # ---------------------------------------------------------------------------
    # The following fulfills bullet point 3(b) in the block-comment close to the top of this file.
    verification_query = "A student answered that %s = %s.  Verify the answer is incorrect, yes or no." % (problem_df['problem'][0], session['student_answer'])

    if DEBUG_LEVEL > 0:
      print(verification_query)

    if CONNECT_TO_CHATGPT_API:
      local_response = llm_interfaces.OPENAI_CLIENT.responses.create(
          model="gpt-5.5",
          instructions="You are a math teacher assistant.",
          input=verification_query
      )

      if local_response.output_text[:3].lower() != "yes":
        student_answer_is_correct = True
  else:
    student_answer_is_correct = True
    if DEBUG_LEVEL > 0:
      print("get_answer_and_reasoning_1() C:  student_answer was correct!")

  student_reasoning_relevance_text = ""
  if student_reasoning_is_relevant_to_problem(session['text_attributes_from_problem'], session['student_reasoning']):
    student_reasoning_relevance_text = "Note: The reasoning you have provided was actually along the lines of what the teacher was looking for.  "

  if student_answer_is_correct and not session['answer_already_correct']:
    session['answer_already_correct'] = True
    session['student_tries'] = 1

  if session['student_tries'] >= session['retry_max_times']:
    session['state_machine_state'] = 0
    session['math_string_problem_index'] += 1
    if session['math_string_problem_index'] >= len(param_math_string_df.problems[0]):
      session['math_string_df_index'] += 1
      session['math_string_problem_index'] = 0
    session['student_tries'] = -1
    logging.info("student_login:  %s, get_answer_and_reasoning_1() B:  Student Reasoning:  %s, Student Tries:  %s, math_chatbot_problem:  What is %s ?, math_chatbot_text:  " % (session['student_login'], session['student_reasoning'], session['student_tries'], problem_df['problem'][0]))
    correct_answer_message = ""
    if session['answer_already_correct']:
      correct_answer_message = "One of the answers you gave was correct!"
    return "The problem was:  %s.  Your problem answer was:  %s.  Your problem reasoning was:  %s.  %s %s" \
           % (problem_df['problem'][0], session['student_answer'], session['student_reasoning'], student_reasoning_relevance_text, correct_answer_message), ""

  leading_question_from_chatgpt = ""
  if not student_answer_is_correct:
    leading_question_from_chatgpt = chatgpt_api_supplies_leading_question(problem_df, session['student_answer'],
                                                                          session['student_reasoning'],
                                                                          session['num_candidate_answers'])

    if EVALUATION_ON:
      print(leading_question_from_chatgpt)
      evaluate_model_performance(correct_answer_from_teacher, leading_question_from_chatgpt)

  session['state_machine_state'] = 1
  logging.info("student_login:  %s, get_answer_and_reasoning_1() A:  Student Reasoning:  %s, Student Tries:  %s, math_chatbot_problem:  What is %s ?, math_chatbot_text:  Clue:  %s" % (session['student_login'], session['student_reasoning'], session['student_tries'], problem_df['problem'][0], student_reasoning_relevance_text + leading_question_from_chatgpt))
  if student_answer_is_correct:
    logging.info("student_login:  %s, get_answer_and_reasoning_1() B:  Your answer %s was correct!." % (session['student_login'], session['student_answer']))

  secondary_text = ""
  if (leading_question_from_chatgpt != "" or student_reasoning_relevance_text != ""):
    secondary_text = "Clue:  " + student_reasoning_relevance_text + leading_question_from_chatgpt

  return "Your problem answer was:  %s.  Your problem reasoning was:  %s.  Let's get more answers and reasoning.  What is %s, and what is your reasoning ? " \
         % (session['student_answer'], session['student_reasoning'], problem_df['problem'][0]), secondary_text


def evaluate_model_performance(correct_answer_from_teacher, mathbot_output_to_evaluate):

  if DEBUG_LEVEL > 0:
    print("Evaluating the math bot output text %s against correct_answer_from_teacher %s, student_resaoning of %s, and text_attributes_from_problem of %s" % (mathbot_output_to_evaluate, correct_answer_from_teacher, session['student_reasoning'], session['text_attributes_from_problem']))
  logging.info("Evaluating the math bot output text %s against correct_answer_from_teacher %s, student_resaoning of %s, and text_attributes_from_problem of %s" % (mathbot_output_to_evaluate, correct_answer_from_teacher, session['student_reasoning'], session['text_attributes_from_problem']))

  chatgpt_output_correlation_vector = np.array([0, 0, 0])
  perfect_correlation_vector = np.array([0, 0, 0])

  chatgpt_output_correlation_distance, chatgpt_output_correlation_vector, perfect_correlation_distance, perfect_correlation_vector = \
    evaluate_performance_of_chatbot_generated_text(chatgpt_output_correlation_vector,
                                                   correct_answer_from_teacher,
                                                   mathbot_output_to_evaluate,
                                                   perfect_correlation_vector,
                                                   session['student_reasoning'],
                                                   session['text_attributes_from_problem'])

  perfect_correlation_distance = vector_tip_distance(perfect_correlation_vector, np.array([0, 0, 0]))

  chatgpt_output_correlation_distance = perfect_correlation_distance - \
                                        vector_tip_distance(chatgpt_output_correlation_vector,
                                                            perfect_correlation_vector)

  print(
    "The distance between the tip of the chatgpt_output_correlation_overall vector and the perfect_correlation_vector is %f" % chatgpt_output_correlation_distance)
  logging.info(
    "student_login:  %s, The distance between the tip of the chatgpt_output_correlation vector %s and the perfect_correlation_vector %s is %f" % (session['student_login'], chatgpt_output_correlation_vector, perfect_correlation_vector, chatgpt_output_correlation_distance))
  if perfect_correlation_distance != 0:
    print("This is a performance score of %s %%" % (
            (chatgpt_output_correlation_distance / perfect_correlation_distance) * 100.0))
    logging.info(
      "student_login:  %s, This is a performance score of %s %%" % (
        session['student_login'],
        (chatgpt_output_correlation_distance / perfect_correlation_distance) * 100.0))


def get_problem_df(param_math_string_df):
  if DEBUG_LEVEL > 0:
    print("session['math_string_df_index'] is %s, session['math_string_problem_index'] is %s" % (session['math_string_df_index'], session['math_string_problem_index']))

  math_problems = param_math_string_df.problems[0]
  math_problem_index = session['math_string_problem_index']
  math_problem = math_problems[math_problem_index]
  problem_df = pd.DataFrame({key: pd.Series(value) for key, value in math_problem.items()})

  return problem_df

