#!/usr/bin/env python3
import asyncio
from datetime import datetime, time
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
import re
from rapidfuzz import fuzz, process
from fastmcp import FastMCP

# Global data storage
sessions_df: Optional[pd.DataFrame] = None
persons_df: Optional[pd.DataFrame] = None

def load_data():
    """Load CSV data into pandas DataFrames"""
    global sessions_df, persons_df
    
    base_path = Path(__file__).parent.parent
    
    # Load conference sessions
    sessions_path = base_path / "conference_sessions.csv"
    sessions_df = pd.read_csv(sessions_path)
    
    # Convert time columns to datetime
    sessions_df['begins_at'] = pd.to_datetime(sessions_df['begins_at'])
    sessions_df['ends_at'] = pd.to_datetime(sessions_df['ends_at'])
    
    # Load persons data
    persons_path = base_path / "persons.csv"
    persons_df = pd.read_csv(persons_path)

def parse_time_input(time_str: str) -> Optional[time]:
    """Parse various time formats into a time object"""
    time_str = time_str.strip().lower()
    
    # Handle formats like "3pm", "15:00", "3:30pm", etc.
    formats = [
        "%I%p",      # 3pm
        "%I:%M%p",   # 3:30pm
        "%H:%M",     # 15:00
        "%H",        # 15
    ]
    
    for fmt in formats:
        try:
            parsed = datetime.strptime(time_str, fmt).time()
            return parsed
        except ValueError:
            continue
    
    return None

# Initialize FastMCP server
mcp = FastMCP("AI4 Conference")

# ---------------- Fuzzy Search Utilities ---------------- #
FUZZY_FIELDS = ["title", "categories", "speakers", "exhibitors"]

def _prepare_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records = []
    for _, row in df.iterrows():
        concat = " | ".join(str(row.get(col, "")) for col in FUZZY_FIELDS if pd.notna(row.get(col)))
        records.append({
            "id": row.get("id"),
            "text": concat,
            "row": row,
        })
    return records

def _fuzzy_search(query: str, df: pd.DataFrame, limit: int = 10, score_cutoff: int = 60):
    records = _prepare_records(df)
    choices = [r["text"] for r in records]
    # Use token_set_ratio to be resilient to ordering / partial tokens
    results = process.extract(
        query,
        choices,
        scorer=fuzz.token_set_ratio,
        limit=limit,
        score_cutoff=score_cutoff,
    )
    # results -> list of tuples (match_text, score, index)
    ranked = []
    for match_text, score, idx in results:
        rec = records[idx]
        ranked.append((score, rec["row"]))
    # Sort descending by score (RapidFuzz already does, but be explicit)
    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked

def _format_session(session: pd.Series) -> str:
    out = f"**{session.get('title', 'No title')}**\n"
    out += f"Time: {session['begins_at'].strftime('%H:%M')} - {session['ends_at'].strftime('%H:%M')}\n"
    out += f"Location: {session.get('place', 'TBA')}\n"
    if pd.notna(session.get('type')):
        out += f"Type: {session['type']}\n"
    if pd.notna(session.get('categories')):
        out += f"Categories: {session['categories']}\n"
    if pd.notna(session.get('speakers')) and str(session.get('speakers')).strip():
        out += f"Speakers: {session['speakers']}\n"
    if pd.notna(session.get('exhibitors')) and str(session.get('exhibitors')).strip():
        out += f"Presented by: {session['exhibitors']}\n"
    return out

@mcp.tool()
def get_sessions_by_time(time: str, day: str = "all") -> str:
    """Find conference sessions happening at a specific time. 
    
    Args:
        time: Time to search for (e.g., '3pm', '15:00', '3:30pm')
        day: Which day to search - 'monday', 'tuesday', 'wednesday', 'day1', 'day2', 'day3', or 'all' (default)
    """
    if sessions_df is None:
        return "Error: Session data not loaded"
    
    parsed_time = parse_time_input(time)
    if not parsed_time:
        return f"Error: Could not parse time '{time}'. Try formats like '3pm', '15:00', or '3:30pm'"
    
    # Filter by day if specified
    filtered_df = sessions_df
    if day.lower() not in ['all', 'any']:
        day_mapping = {
            'monday': '2025-08-11', 'day1': '2025-08-11',
            'tuesday': '2025-08-12', 'day2': '2025-08-12', 
            'wednesday': '2025-08-13', 'day3': '2025-08-13'
        }
        
        target_date = day_mapping.get(day.lower())
        if target_date:
            filtered_df = sessions_df[sessions_df['begins_at'].dt.date == pd.to_datetime(target_date).date()]
        else:
            return f"Invalid day '{day}'. Use 'monday', 'tuesday', 'wednesday', 'day1', 'day2', 'day3', or 'all'"
    
    # Filter sessions that are active at the target time
    mask = (
        (filtered_df['begins_at'].dt.time <= parsed_time) &
        (filtered_df['ends_at'].dt.time > parsed_time)
    )
    
    matching_sessions = filtered_df[mask]
    
    if matching_sessions.empty:
        day_info = f" on {day}" if day.lower() != 'all' else " across all days"
        return f"No sessions found at {time}{day_info}"
    
    day_info = f" ({day})" if day.lower() != 'all' else ""
    result_text = f"Sessions at {time}{day_info}:\n\n"
    
    for _, session in matching_sessions.iterrows():
        day_name = session['begins_at'].strftime('%A')
        result_text += f"**{session.get('title', 'No title')}** ({day_name})\n"
        result_text += f"Time: {session['begins_at'].strftime('%H:%M')} - {session['ends_at'].strftime('%H:%M')}\n"
        result_text += f"Location: {session.get('place', 'TBA')}\n"
        if pd.notna(session.get('type')):
            result_text += f"Type: {session['type']}\n"
        if pd.notna(session.get('categories')):
            result_text += f"Categories: {session['categories']}\n"
        if pd.notna(session.get('speakers')) and str(session.get('speakers')).strip():
            result_text += f"Speakers: {session['speakers']}\n"
        if pd.notna(session.get('exhibitors')) and str(session.get('exhibitors')).strip():
            result_text += f"Presented by: {session['exhibitors']}\n"
        if pd.notna(session.get('format')):
            result_text += f"Format: {session['format']}\n"
        result_text += "\n"
    
    return result_text

@mcp.tool()
def find_sessions_by_topic(topic: str) -> str:
    """Find conference sessions related to a specific topic or interest (e.g., 'MCP', 'AI', 'machine learning')"""
    if sessions_df is None:
        return "Error: Session data not loaded"
    
    topic_lower = topic.lower()
    
    # Search in title, categories, speakers, and exhibitors (convert to string first to handle NaN)
    mask = (
        sessions_df['title'].astype(str).str.lower().str.contains(topic_lower, na=False) |
        sessions_df['categories'].astype(str).str.lower().str.contains(topic_lower, na=False) |
        sessions_df['speakers'].astype(str).str.lower().str.contains(topic_lower, na=False) |
        sessions_df['exhibitors'].astype(str).str.lower().str.contains(topic_lower, na=False)
    )
    
    matching_sessions = sessions_df[mask]
    
    # Fuzzy fallback
    if matching_sessions.empty:
        fuzzy_ranked = _fuzzy_search(topic, sessions_df, limit=8, score_cutoff=55)
        if not fuzzy_ranked:
            return f"No sessions found for topic: {topic} (even with fuzzy search)"
        result_text = f"(Fuzzy) Sessions similar to '{topic}':\n\n"
        for score, row in fuzzy_ranked:
            result_text += _format_session(row)
            result_text += f"Match Score: {score}\n\n"
        return result_text
    
    result_text = f"Sessions related to '{topic}':\n\n"
    for _, session in matching_sessions.iterrows():
        day_name = session['begins_at'].strftime('%A')
        result_text += f"**{session.get('title', 'No title')}** ({day_name})\n"
        result_text += f"Time: {session['begins_at'].strftime('%H:%M')} - {session['ends_at'].strftime('%H:%M')}\n"
        result_text += f"Location: {session.get('place', 'TBA')}\n"
        if pd.notna(session.get('type')):
            result_text += f"Type: {session['type']}\n"
        if pd.notna(session.get('categories')):
            result_text += f"Categories: {session['categories']}\n"
        if pd.notna(session.get('speakers')) and str(session.get('speakers')).strip():
            result_text += f"Speakers: {session['speakers']}\n"
        if pd.notna(session.get('exhibitors')) and str(session.get('exhibitors')).strip():
            result_text += f"Presented by: {session['exhibitors']}\n"
        if pd.notna(session.get('format')):
            result_text += f"Format: {session['format']}\n"
        result_text += "\n"
    
    return result_text

@mcp.tool()
def get_daily_schedule(day: str = "monday") -> str:
    """Get the daily schedule of conference sessions for a specific day.
    
    Args:
        day: Which day to get schedule for - 'monday', 'tuesday', 'wednesday', 'day1', 'day2', 'day3', or 'all'
    """
    if sessions_df is None:
        return "Error: Session data not loaded"
    
    # Map day names to dates
    day_mapping = {
        'monday': '2025-08-11', 'day1': '2025-08-11',
        'tuesday': '2025-08-12', 'day2': '2025-08-12', 
        'wednesday': '2025-08-13', 'day3': '2025-08-13',
        'all': None
    }
    
    target_date = day_mapping.get(day.lower())
    if target_date is None and day.lower() != 'all':
        return f"Invalid day '{day}'. Use 'monday', 'tuesday', 'wednesday', 'day1', 'day2', 'day3', or 'all'"
    
    # Filter by day if not 'all'
    if day.lower() == 'all':
        filtered_sessions = sessions_df.sort_values('begins_at')
        result_text = f"Full Conference Schedule (All Days):\n\n"
    else:
        if target_date is not None:
            target_datetime = pd.to_datetime(target_date)
            filtered_sessions = sessions_df[
                sessions_df['begins_at'].dt.date == target_datetime.date()
            ].sort_values('begins_at')
            day_name = target_datetime.strftime('%A')
            result_text = f"Conference Schedule for {day_name}:\n\n"
        else:
            return f"Error: Could not determine date for '{day}'"
    
    if filtered_sessions.empty:
        return f"No sessions found for {day}"
    
    # Show sessions (limit to reasonable number)
    session_limit = 30 if day.lower() == 'all' else 50
    
    for _, session in filtered_sessions.head(session_limit).iterrows():
        day_name = session['begins_at'].strftime('%A') if day.lower() == 'all' else ""
        day_prefix = f"({day_name}) " if day_name else ""
        
        result_text += f"**{day_prefix}{session.get('title', 'No title')}**\n"
        result_text += f"Time: {session['begins_at'].strftime('%H:%M')} - {session['ends_at'].strftime('%H:%M')}\n"
        result_text += f"Location: {session.get('place', 'TBA')}\n"
        if pd.notna(session.get('type')):
            result_text += f"Type: {session['type']}\n"
        if pd.notna(session.get('categories')):
            result_text += f"Categories: {session['categories']}\n"
        result_text += "\n"
    
    total_sessions = len(filtered_sessions)
    if total_sessions > session_limit:
        result_text += f"... and {total_sessions - session_limit} more sessions for {day}\n"
    
    return result_text

@mcp.tool()
def plan_conference_day(interests: str) -> str:
    """Get personalized conference day planning based on interests (comma-separated)"""
    if sessions_df is None:
        return "Error: Session data not loaded"
    
    interest_list = [interest.strip() for interest in interests.split(",")]
    
    all_relevant_sessions = []
    for interest in interest_list:
        interest_lower = interest.lower()
        mask = (
            sessions_df['title'].astype(str).str.lower().str.contains(interest_lower, na=False) |
            sessions_df['categories'].astype(str).str.lower().str.contains(interest_lower, na=False) |
            sessions_df['speakers'].astype(str).str.lower().str.contains(interest_lower, na=False) |
            sessions_df['exhibitors'].astype(str).str.lower().str.contains(interest_lower, na=False)
        )
        matching = sessions_df[mask].copy()
        matching['matched_interest'] = interest
        all_relevant_sessions.append(matching)
    
    if not all_relevant_sessions:
        return f"No sessions found matching your interests: {interests}"
    
    # Combine and remove duplicates
    combined_df = pd.concat(all_relevant_sessions).drop_duplicates(subset=['id'])
    combined_df = combined_df.sort_values('begins_at')
    
    result_text = f"Personalized Conference Plan for: {interests}\n\n"
    for _, session in combined_df.head(15).iterrows():
        result_text += f"**{session.get('title', 'No title')}**\n"
        result_text += f"Time: {session['begins_at'].strftime('%H:%M')} - {session['ends_at'].strftime('%H:%M')}\n"
        result_text += f"Location: {session.get('place', 'TBA')}\n"
        result_text += f"Relevant to: {session['matched_interest']}\n"
        if pd.notna(session.get('categories')):
            result_text += f"Categories: {session['categories']}\n"
        if pd.notna(session.get('speakers')):
            result_text += f"Speakers: {session['speakers']}\n"
        result_text += "\n"
    
    total_relevant = len(combined_df)
    if total_relevant > 15:
        result_text += f"... and {total_relevant - 15} more relevant sessions\n"
    
    return result_text

@mcp.tool()
def get_session_details(session_title: str) -> str:
    """Get detailed information about a specific session by searching for its title"""
    if sessions_df is None:
        return "Error: Session data not loaded"
    
    # Search for sessions with matching title (partial match)
    mask = sessions_df['title'].str.lower().str.contains(session_title.lower(), na=False)
    matching_sessions = sessions_df[mask]
    
    # Fuzzy fallback on titles only if no direct match
    if matching_sessions.empty:
        title_df = sessions_df[['title', 'begins_at', 'ends_at', 'place', 'type', 'format', 'categories', 'speakers', 'exhibitors', 'max_seats', 'remaining_seats', 'id']].copy()
        fuzzy_ranked = _fuzzy_search(session_title, title_df, limit=5, score_cutoff=50)
        if not fuzzy_ranked:
            return f"No session found with title containing: {session_title} (even with fuzzy search)"
        # Reconstruct a DataFrame-like list from fuzzy results
        matching_sessions = [row for score, row in fuzzy_ranked]
        is_fuzzy = True
    else:
        is_fuzzy = False
    
    result_text = f"Session Details for '{session_title}':\n\n"
    
    iterable = matching_sessions.iterrows() if isinstance(matching_sessions, pd.DataFrame) else enumerate(matching_sessions)
    for _, session in iterable:
        day_name = session['begins_at'].strftime('%A, %B %d')
        result_text += f"**{session.get('title', 'No title')}**\n"
        result_text += f"📅 Date: {day_name}\n"
        result_text += f"🕒 Time: {session['begins_at'].strftime('%H:%M')} - {session['ends_at'].strftime('%H:%M')}\n"
        result_text += f"📍 Location: {session.get('place', 'TBA')}\n"
        
        if pd.notna(session.get('type')):
            result_text += f"🎯 Type: {session['type']}\n"
        if pd.notna(session.get('format')):
            result_text += f"💻 Format: {session['format']}\n"
        if pd.notna(session.get('categories')):
            result_text += f"🏷️ Categories: {session['categories']}\n"
        if pd.notna(session.get('speakers')) and str(session.get('speakers')).strip():
            result_text += f"🎤 Speakers: {session['speakers']}\n"
        if pd.notna(session.get('exhibitors')) and str(session.get('exhibitors')).strip():
            result_text += f"🏢 Presented by: {session['exhibitors']}\n"
        
        # Additional details
        if pd.notna(session.get('max_seats')):
            result_text += f"🪑 Max Seats: {session['max_seats']}\n"
        if pd.notna(session.get('remaining_seats')):
            result_text += f"🟢 Remaining Seats: {session['remaining_seats']}\n"
        
        # Check if RSVP required
        if 'RSVP' in str(session.get('title', '')).upper():
            result_text += f"⚠️ **RSVP Required**\n"
        
        if 'is_fuzzy' in locals() and is_fuzzy:
            result_text += "(Fuzzy matched)\n"
        result_text += "\n"
    
    return result_text

@mcp.tool()
def search_sessions(query: str, limit: int = 10) -> str:
    """Unified smart search across sessions using exact + fuzzy matching.
    Applies exact token filtering first; if no hits, falls back to fuzzy ranking.
    Returns top matches with scores when fuzzy is used.
    """
    if sessions_df is None:
        return "Error: Session data not loaded"
    q = query.strip()
    if not q:
        return "Error: Empty query"
    q_lower = q.lower()
    mask = (
        sessions_df['title'].astype(str).str.lower().str.contains(q_lower, na=False) |
        sessions_df['categories'].astype(str).str.lower().str.contains(q_lower, na=False) |
        sessions_df['speakers'].astype(str).str.lower().str.contains(q_lower, na=False) |
        sessions_df['exhibitors'].astype(str).str.lower().str.contains(q_lower, na=False)
    )
    subset = sessions_df[mask].copy()
    fuzzy_used = False
    ranked = []
    if subset.empty:
        ranked = _fuzzy_search(q, sessions_df, limit=limit, score_cutoff=50)
        if not ranked:
            return f"No sessions found for query: {query}"
        fuzzy_used = True
    else:
        # Provide up to limit sorted by start time
        subset = subset.sort_values('begins_at').head(limit)
    out = f"Search results for '{query}':\n\n"
    if fuzzy_used:
        for score, row in ranked[:limit]:
            out += _format_session(row)
            out += f"Match Score: {score}\n\n"
    else:
        for _, row in subset.iterrows():
            out += _format_session(row) + "\n"
    return out

@mcp.tool()
def smart_search(nl_query: str) -> str:
    """Natural language smart search.
    Examples:
      - "chaos workshop monday"
      - "monday 10:30 chaos"
      - "what's on tuesday at 3pm about agents"
    Extracts day, time, and keyword tokens; performs scoped fuzzy search.
    """
    if sessions_df is None:
        return "Error: Session data not loaded"
    q = nl_query.strip()
    if not q:
        return "Error: Empty query"
    text = q.lower()
    day_tokens = {
        'monday': '2025-08-11', 'tuesday': '2025-08-12', 'wednesday': '2025-08-13',
        'day1': '2025-08-11', 'day2': '2025-08-12', 'day3': '2025-08-13'
    }
    chosen_day = None
    for dtok in day_tokens:
        if re.search(rf"\b{dtok}\b", text):
            chosen_day = day_tokens[dtok]
            text = re.sub(rf"\b{dtok}\b", " ", text)
            break
    # time patterns
    time_pattern = r"(\b\d{1,2}:\d{2}\b|\b\d{1,2}(?:am|pm)\b)"
    time_match = re.search(time_pattern, text)
    time_str = None
    if time_match:
        time_str = time_match.group(0)
        text = text.replace(time_str, " ")
    # remaining keywords
    keywords = re.sub(r"\s+", " ", text).strip()
    working_df = sessions_df
    if chosen_day:
        day_date = pd.to_datetime(chosen_day).date()
        working_df = working_df[working_df['begins_at'].dt.date == day_date]
        if working_df.empty:
            return f"No sessions for that day ({chosen_day})."
    if time_str:
        parsed = parse_time_input(time_str)
        if parsed:
            mask_time = (
                (working_df['begins_at'].dt.time <= parsed) &
                (working_df['ends_at'].dt.time > parsed)
            )
            working_df = working_df[mask_time]
            if working_df.empty:
                return f"No sessions at {time_str} for that day/time scope." 
    if keywords:
        fuzzy_ranked = _fuzzy_search(keywords, working_df, limit=10, score_cutoff=45)
        if not fuzzy_ranked:
            return f"No sessions matched '{keywords}' in scope (day/time filters applied)."
        header = f"Smart search for: '{nl_query}'\n"
        meta = []
        if chosen_day:
            meta.append(pd.to_datetime(chosen_day).strftime('%A'))
        if time_str:
            meta.append(time_str)
        if meta:
            header += f"Scope: {' / '.join(meta)}\n\n"
        out = header
        for score, row in fuzzy_ranked:
            out += _format_session(row)
            out += f"Match Score: {score}\n\n"
        return out
    else:
        # No keywords, just list scoped sessions
        if working_df.empty:
            return f"No sessions found for scope."
        out = f"Sessions for scope (query: '{nl_query}'):\n\n"
        for _, row in working_df.sort_values('begins_at').head(12).iterrows():
            out += _format_session(row) + "\n"
        return out

@mcp.tool()
def get_conference_overview() -> str:
    """Get a high-level overview of the conference including days, session counts, and key info"""
    if sessions_df is None:
        return "Error: Session data not loaded"
    
    # Get overview stats
    total_sessions = len(sessions_df)
    days = sessions_df['begins_at'].dt.date.unique()
    days_formatted = [pd.to_datetime(str(day)).strftime('%A, %B %d') for day in sorted(days)]
    
    # Count by day
    day_counts = sessions_df.groupby(sessions_df['begins_at'].dt.date).size()
    
    # Get unique categories and locations
    categories = sessions_df['categories'].dropna().unique()
    locations = sessions_df['place'].dropna().unique()
    
    result_text = "🎯 Conference Overview\n\n"
    result_text += f"**Conference Dates:** {', '.join(days_formatted)}\n"
    result_text += f"**Total Sessions:** {total_sessions}\n\n"
    
    result_text += "**Sessions by Day:**\n"
    for day, count in day_counts.items():
        day_name = pd.to_datetime(str(day)).strftime('%A')
        result_text += f"- {day_name}: {count} sessions\n"
    
    result_text += f"\n**Available Categories:** {len(categories)} different tracks\n"
    result_text += f"**Venue Locations:** {len(locations)} different rooms/spaces\n\n"
    
    # Show popular categories (top 10)
    category_counts = sessions_df['categories'].value_counts().head(10)
    result_text += "**Popular Session Categories:**\n"
    for category, count in category_counts.items():
        if pd.notna(str(category)):
            result_text += f"- {category}: {count} sessions\n"
    
    return result_text

@mcp.tool()
def find_keynotes_and_featured() -> str:
    """Find keynote sessions and other featured/high-priority sessions"""
    if sessions_df is None:
        return "Error: Session data not loaded"
    
    # Find keynotes and important session types
    important_types = ['Keynote', 'keynote', 'Fireside Chat', 'Panel Session']
    keynotes = sessions_df[
        sessions_df['type'].isin(important_types) | 
        sessions_df['title'].str.contains('Keynote', na=False)
    ].sort_values('begins_at')
    
    if keynotes.empty:
        return "No keynote or featured sessions found"
    
    result_text = "🎤 Keynotes & Featured Sessions:\n\n"
    
    for _, session in keynotes.iterrows():
        day_name = session['begins_at'].strftime('%A')
        result_text += f"**{session.get('title', 'No title')}** ({day_name})\n"
        result_text += f"Time: {session['begins_at'].strftime('%H:%M')} - {session['ends_at'].strftime('%H:%M')}\n"
        result_text += f"Type: {session.get('type', 'Featured')}\n"
        result_text += f"Location: {session.get('place', 'TBA')}\n"
        if pd.notna(session.get('speakers')):
            result_text += f"Speakers: {session['speakers']}\n"
        result_text += "\n"
    
    return result_text

def main():
    """Main entry point for the MCP server"""
    # Load data on startup
    load_data()
    
    # Run the FastMCP server
    mcp.run()

if __name__ == "__main__":
    main()