"""The research agent: one search tool, one agent, one task."""
from datetime import date

from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool
from ddgs import DDGS


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Input is a short search query."""
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as error:
        return f"Search failed: {error}"
    if not results:
        return "No results found."
    # Keep the text short so we stay within Groq's free token limits
    return "\n\n".join(
        f"Title: {r['title']}\nURL: {r['href']}\nSummary: {r['body'][:300]}"
        for r in results
    )


def run_research(topic: str, api_key: str) -> str:
    llm = LLM(
        model="groq/openai/gpt-oss-120b",  # "groq/" tells CrewAI to use Groq
        api_key=api_key,
        temperature=0.3,
        max_tokens=3000,
        reasoning_effort="low",
    )

    researcher = Agent(
        role="Research Analyst",
        goal="Research a topic and write an accurate, clear report",
        backstory="You are a careful researcher who only states what sources support.",
        tools=[web_search],
        llm=llm,
        max_iter=5,  # stops the agent from searching forever
        allow_delegation=False,
        verbose=True,  # shows the agent's steps in the Streamlit logs
    )

    task = Task(
        description=(
            "Today is {today}. Research this topic: {topic}\n"
            "Use web_search 2 or 3 times with different queries. "
            "Do not invent facts or links."
        ),
        expected_output=(
            "A Markdown report of 500-700 words with: title, introduction, "
            "key findings, conclusion, and a Sources list of the URLs you used."
        ),
        agent=researcher,
    )

    crew = Crew(agents=[researcher], tasks=[task])
    result = crew.kickoff(inputs={"topic": topic, "today": date.today().isoformat()})
    return result.raw
