import json
import mailbox
import sqlite3
from datetime import datetime
from email.message import EmailMessage

from ftt.contracts import Identity, Message
from ftt.loaders import gmail, imessage, merge, slack, slug


def test_slack_export(tmp_path):
    (tmp_path / "users.json").write_text(json.dumps([
        {"id": "U1", "name": "jordan", "real_name": "Jordan Lee", "profile": {"email": "jordan@example.com"}},
        {"id": "U2", "name": "alexc", "real_name": "Alex Chen", "profile": {}}]))
    (tmp_path / "channels.json").write_text(json.dumps([{"id": "C1", "name": "planning", "members": ["U1", "U2"]}]))
    (tmp_path / "planning").mkdir()
    (tmp_path / "planning" / "2026-10-14.json").write_text(json.dumps([
        {"type": "message", "user": "U2", "text": "can we lock 2.4M for Q4?", "ts": "1792000000.000100"},
        {"type": "message", "user": "U1", "text": "yes", "ts": "1792000100.000200", "thread_ts": "1792000000.000100"},
        {"type": "message", "subtype": "channel_join", "user": "U1", "text": "joined", "ts": "1792000200.0"}]))
    msgs, ids = slack.load(tmp_path)
    assert len(msgs) == 2
    assert msgs[1].thread_id == msgs[0].thread_id and msgs[1].reply_to == msgs[0].msg_id
    assert msgs[0].container == "#planning" and set(msgs[0].participants) == {"jordan_example_com", "u2"}
    assert {i.display_name for i in ids} == {"Jordan Lee", "Alex Chen"}


def test_gmail_mbox_threads_and_strips_quotes(tmp_path):
    box = mailbox.mbox(str(tmp_path / "mail.mbox"))
    first = EmailMessage()
    first["From"], first["To"], first["Subject"] = "Jordan Lee <jordan@example.com>", "alex@example.com", "Q4 targets"
    first["Date"], first["Message-ID"] = "Thu, 15 Oct 2026 09:03:00 -0400", "<a1@example.com>"
    first.set_content("Confirming $2.4M as the Q4 target.")
    reply = EmailMessage()
    reply["From"], reply["To"], reply["Subject"] = "Alex Chen <alex@example.com>", "jordan@example.com", "Re: Q4 targets"
    reply["Date"], reply["Message-ID"] = "Thu, 15 Oct 2026 09:30:00 -0400", "<a2@example.com>"
    reply["In-Reply-To"], reply["References"] = "<a1@example.com>", "<a1@example.com>"
    reply.set_content("Confirmed.\n\nOn Thu, Oct 15, 2026 Jordan wrote:\n> Confirming $2.4M")
    box.add(first)
    box.add(reply)
    box.flush()
    msgs, ids = gmail.load(tmp_path / "mail.mbox")
    assert [m.text for m in msgs] == ["Confirming $2.4M as the Q4 target.", "Confirmed."]
    assert msgs[0].thread_id == msgs[1].thread_id
    assert {i.person_id for i in ids} == {"jordan_example_com", "alex_example_com"}


def test_imessage_chat_db(tmp_path):
    db = sqlite3.connect(tmp_path / "chat.db")
    db.executescript("""
        create table handle(ROWID integer primary key, id text);
        create table chat(ROWID integer primary key, chat_identifier text, display_name text);
        create table message(ROWID integer primary key, text text, date integer, is_from_me integer, handle_id integer);
        create table chat_message_join(chat_id integer, message_id integer);
        create table chat_handle_join(chat_id integer, handle_id integer);
        insert into handle values (1, '+15550102');
        insert into chat values (1, '+15550102', '');
        insert into chat_handle_join values (1, 1);
        insert into message values (1, 'navy or teal for the logo?', 781210000000000000, 0, 1);
        insert into message values (2, 'teal', 781210060000000000, 1, 0);
        insert into message values (3, null, 781210070000000000, 0, 1);
        insert into chat_message_join values (1, 1), (1, 2), (1, 3);
    """)
    db.commit()
    db.close()
    msgs, ids = imessage.load(tmp_path / "chat.db", me="+15550100")
    assert [m.text for m in msgs] == ["navy or teal for the logo?", "teal"]
    assert msgs[0].author_id == "15550102" and msgs[1].author_id == "15550100"
    assert msgs[0].ts.year == 2025


def test_merge_links_handles_into_one_person(tmp_path):
    ids = [Identity("alex_example_com", "Alex Chen", {"gmail": ["alex@example.com"]}),
           Identity("15550101", "+15550101", {"imessage": ["+15550101"]})]
    msgs = [Message("m1", "imessage", "t", "15550101", ["15550101", "me"], datetime(2026, 1, 1), "hi")]
    mapping = tmp_path / "people.json"
    mapping.write_text(json.dumps({"alex_chen": {"display_name": "Alex Chen", "handles": ["alex@example.com", "+15550101"]}}))
    msgs, ids = merge(msgs, ids, mapping)
    assert [i.person_id for i in ids] == ["alex_chen"]
    assert msgs[0].author_id == "alex_chen" and slug("+15550101") == "15550101"
