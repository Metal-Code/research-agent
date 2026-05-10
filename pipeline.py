from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain

def run_research_pipeline(topic : str) -> dict:
    state = {}
    print("\n" + " ="*50)
    print("step 1- search agent started working...")
    print("\n" + " ="*50)

    #step 1 - search_agent
    search_agent = build_search_agent()
    searched_result = search_agent.invoke({
        "messages" : [("user", f"Find recent, reliable and detailed information about : {topic}")]
    })
    state["searched_results"] = searched_result['messages'][-1].content
    print("\n search result : ",state["searched_results"])


    #step 2 - reader_agent
    print("\n" + " ="*50)
    print("step 1- reader agent is scraping top resources...")
    print("\n" + " ="*50)

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages" : [("user",
                       f"Based on following search results about '{topic}',"
                       f"pick the most relevant URL and scrape it for deeper content.\n\n"
                       f"Search Results : \n {state['searched_results'][:800]}"
                       )]
    })
    state['scraped_content'] = reader_result['messages'][-1].content

    print("\nscraped content \n", state['scraped_content'])


    #step 3 - writer chain
    print("\n" + " ="*50)
    print("step 1- reader agent is scraping top resources...")
    print("\n" + " ="*50)

    researched_combined = (
        f"SEARCH RESULTS : \n {state['searched_results']}\n\n"
        f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
    )

    state['report'] = writer_chain.invoke({
        "topic" : topic,
        "research" : researched_combined
    })

    print("\n Final Report\n", state['report'])

    #step 4 - critic report
    print("\n" + " ="*50)
    print("step 1- critic is reviewing...")
    print("\n" + " ="*50)

    state['feedback'] = critic_chain.invoke({
        "report" : state['report']
    })

    print("\n critic report \n", state['feedback'])

    return state


if __name__ == "__main__":
    topic = input("\nEnter your research topic: ")
    run_research_pipeline(topic)

