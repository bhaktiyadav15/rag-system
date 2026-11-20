import os
import time

import pandas as pd
from dotenv import load_dotenv
from faker import Faker
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

client = OpenAI(
    api_key = os.environ.get("GOOGLE_API_KEY"),
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
)
fake = Faker()

# Define the Pydantic Models for Structured Output
class JiraTicket(BaseModel):
    ticket_id: str
    title: str
    description: str
    assignee: str
    created_date: str
    
class ConfluenceDoc(BaseModel):
    doc_id: str
    related_ticket_id: str
    title: str
    body: str
    author: str
    created_date: str

class PullRequest(BaseModel):
    pr_id: str
    related_ticket_id: str
    author: str
    commit_message: str
    files_changed: list[str]

class SlackMessage(BaseModel):
    timestamp: str
    user: str
    message: str
    channel: str

class SlackThread(BaseModel):
    messages: list[SlackMessage]

# Generate Jira Tickets
def generate_jira_ticket(ticket_id: str, assignee: str) -> JiraTicket:
    completion = client.beta.chat.completions.parse(
        model = "gemini-3.5-flash-lite",
        messages = [
            {"role": "system", "content": "You are a product manager writing a Jira ticket for a backend software team."},
            {"role": "user", "content": f"Write a Jira ticket about a database migration bug. The ID is {ticket_id} and it is assigned to {assignee}."}
        ],
        response_format = JiraTicket,
    )
    return completion.choices[0].message.parsed

# Generate Confluence documents
def generate_confluence_doc(ticket: JiraTicket) -> ConfluenceDoc:
    completion = client.beta.chat.completions.parse(
        model = 'gemini-3.5-flash-lite',
        messages = [
            {"role": "system", "content": "You are a senior engineer writing a technical design document."},
            {"role": "user", "content": f"Write a Confluence design document detailing the architecture to solve {ticket.ticket_id}: '{ticket.title}'. Make sure to explicitly mention the Jira ticket ID."}
        ],
        response_format = ConfluenceDoc,
    )
    return completion.choices[0].message.parsed

# Generate pull requests
def generate_pull_request(ticket: JiraTicket) -> PullRequest:
    completion = client.beta.chat.completions.parse(
        model =  'gemini-3.5-flash-lite',
        messages = [
            {"role": "system", "content": "You are a developer submitting a GitHub pull request."},
            {"role": "user", "content": f"Write a Pull Request submitted by {ticket.assignee} that implements the code for {ticket.ticket_id}. Include the ticket ID in the PR commit message."}
        ],
        response_format = PullRequest,
    )
    return completion.choices[0].message.parsed

# Generate Interconnected Slack Threads
def generate_slack_thread(ticket: JiraTicket, pr: PullRequest, doc: ConfluenceDoc) -> list[SlackMessage]:
    completion = client.beta.chat.completions.parse(
        model = "gemini-3.5-flash-lite",
        messages = [
            {"role": "system", "content": "You are simulating a developer Slack channel."},
            {"role": "user", "content": f"Create a 4-message conversation between {ticket.assignee} and another developer. They are discussing the review of PR {pr.pr_id} which solves {ticket.ticket_id}, and referencing the design in Confluence Doc {doc.doc_id}. They must mention these IDs directly."}
        ],
        # Expect a list of messages
        response_format = SlackThread,
    )
    return completion.choices[0].message.parsed.messages

# --- Execution ---
if __name__ == "__main__":
    # Create organized folders for the output
    base_dir = "synthetic_data"
    os.makedirs(f"{base_dir}/jira", exist_ok=True)
    os.makedirs(f"{base_dir}/confluence", exist_ok=True)
    os.makedirs(f"{base_dir}/github", exist_ok=True)
    os.makedirs(f"{base_dir}/slack", exist_ok=True)

    developers = [fake.name() for _ in range(5)]
    total_to_generate = 20
    
    for i in range(1, total_to_generate + 1):
        ticket_id = f"PAY-{100 + i}"
        assignee = developers[i % len(developers)]
        print(f"\n--- Generating Data Set {i}/{total_to_generate} for {ticket_id} ---")
        
        try:
            print("Generating Jira Ticket...")
            ticket = generate_jira_ticket(ticket_id, assignee)
            
            print("Generating Confluence Spec...")
            doc = generate_confluence_doc(ticket)
            
            print("Generating GitHub PR...")
            pr = generate_pull_request(ticket)
            
            print("Generating Slack Discussion...")
            slack_thread = generate_slack_thread(ticket, pr, doc)
            
            # Save files into their specific subfolders
            with open(f"{base_dir}/jira/{ticket.ticket_id}.md", "w") as f:
                f.write(f"# {ticket.ticket_id}: {ticket.title}\n\n**Assignee:** {ticket.assignee}\n\n**Date:** {ticket.created_date}\n\n{ticket.description}")
                
            with open(f"{base_dir}/confluence/{doc.doc_id}.md", "w") as f:
                f.write(f"# {doc.title} ({doc.doc_id})\n\n**Author:** {doc.author}\n**Related Ticket:** {doc.related_ticket_id}\n\n{doc.body}")
                
            with open(f"{base_dir}/github/{pr.pr_id}.json", "w") as f:
                f.write(pr.model_dump_json(indent=4))
                
            # Append Slack messages to the CSV in the slack folder
            slack_csv_path = f"{base_dir}/slack/slack_history.csv"
            slack_df = pd.DataFrame([msg.model_dump() for msg in slack_thread])
            file_exists = os.path.isfile(slack_csv_path)
            slack_df.to_csv(slack_csv_path, mode='a', header=not file_exists, index=False)
            
            print(f"Success! Saved files for {ticket_id}.")
            
        except Exception as e: # noqa: BLE001
            print(f"Failed to generate data for {ticket_id}. Error: {e}")
        
        if i < total_to_generate:
            print("Sleeping for 60 seconds to prevent 429 Rate Limit errors...")
            time.sleep(60)

    print("\nBatch generation complete!")