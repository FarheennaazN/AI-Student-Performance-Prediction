"""AI-Based Student Performance Prediction System - Flask application.
Run:  python app.py   then open http://127.0.0.1:5000
"""
import csv
import io
import json
import os
from functools import wraps

import joblib
import numpy as np
import pandas as pd
from flask import (Flask, abort, flash, jsonify, redirect, render_template,
                   request, send_file, session, url_for)
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from werkzeug.security import check_password_hash, generate_password_hash

import train_model
from database import get_db, init_db
from train_model import FEATURES, METRICS_PATH, MODEL_PATH, classify

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-in-production")
LOW_ATTENDANCE = 75

_model = None


# ----------------------------------------------------------------- ML helpers
def get_model():
    """Load the trained model (trains it first if models/model.pkl is missing)."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            train_model.main()
        _model = joblib.load(MODEL_PATH)
    return _model


def predict(attendance, internal, assignment, previous):
    row = pd.DataFrame([[attendance, internal, assignment, previous]], columns=FEATURES)
    score = float(np.clip(get_model().predict(row)[0], 0, 100))
    category = classify(score)
    at_risk = category == "Poor" or attendance < LOW_ATTENDANCE or score < 50
    return {"score": round(score, 1), "category": category, "at_risk": bool(at_risk)}


def recommendations(att, internal, assign, prev, res):
    tips = []
    if att < LOW_ATTENDANCE:
        tips.append(f"Attendance is {att:.0f}% (below {LOW_ATTENDANCE}%). Counsel the student and track weekly attendance.")
    if internal < 50:
        tips.append("Internal marks are low. Arrange remedial classes and short weekly tests.")
    elif internal < 65:
        tips.append("Internal marks can improve with regular practice and doubt-clearing sessions.")
    if assign < 60:
        tips.append("Assignment scores are weak. Set interim deadlines and give feedback on each submission.")
    if prev < 50:
        tips.append("Previous semester result is poor. Revise prerequisite topics and assign a peer mentor.")
    if res["category"] == "Poor":
        tips.append("HIGH RISK: schedule a meeting with the student/parents and create an improvement plan.")
    elif res["category"] == "Average":
        tips.append("Good potential: focused revision and consistent attendance can lift the student to Good.")
    elif res["category"] == "Good":
        tips.append("Doing well. Encourage practice with advanced problems to reach Excellent.")
    else:
        tips.append("Excellent performance. Encourage peer tutoring, projects and competitions.")
    return tips


# ------------------------------------------------------------ DB / seed helpers
def save_prediction(db, student_id, res):
    db.execute(
        """INSERT INTO predictions (student_id, predicted_score, category, at_risk, predicted_at)
           VALUES (?,?,?,?,CURRENT_TIMESTAMP)
           ON CONFLICT(student_id) DO UPDATE SET predicted_score=excluded.predicted_score,
           category=excluded.category, at_risk=excluded.at_risk, predicted_at=CURRENT_TIMESTAMP""",
        (student_id, res["score"], res["category"], int(res["at_risk"])))


def bootstrap():
    init_db()
    with get_db() as db:
        if db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            db.execute("INSERT INTO users (name, username, password_hash, role) VALUES (?,?,?,?)",
                       ("Administrator", "admin", generate_password_hash("admin123"), "admin"))
        if db.execute("SELECT COUNT(*) FROM students").fetchone()[0] == 0:
            with open(os.path.join(BASE, "dataset", "sample_students.csv"), newline="") as fh:
                for r in csv.DictReader(fh):
                    vals = [float(r[k]) for k in ("attendance", "internal_marks", "assignment_score", "previous_result")]
                    cur = db.execute(
                        """INSERT INTO students (name, usn, department, semester, attendance,
                           internal_marks, assignment_score, previous_result) VALUES (?,?,?,?,?,?,?,?)""",
                        (r["name"], r["usn"], r["department"], int(r["semester"]), *vals))
                    save_prediction(db, cur.lastrowid, predict(*vals))


STUDENT_SQL = """SELECT s.*, p.predicted_score, p.category, p.at_risk
                 FROM students s LEFT JOIN predictions p ON p.student_id = s.id"""


def parse_student(form):
    errors, data = [], {}
    for k in ("name", "usn", "department"):
        data[k] = form.get(k, "").strip()
        if not data[k]:
            errors.append(f"{k.upper() if k == 'usn' else k.capitalize()} is required.")
    data["usn"] = data["usn"].upper()
    try:
        data["semester"] = int(form.get("semester", ""))
        if not 1 <= data["semester"] <= 8:
            raise ValueError
    except ValueError:
        errors.append("Semester must be between 1 and 8.")
    for k, label in (("attendance", "Attendance"), ("internal_marks", "Internal marks"),
                     ("assignment_score", "Assignment score"), ("previous_result", "Previous semester result")):
        try:
            data[k] = float(form.get(k, ""))
            if not 0 <= data[k] <= 100:
                raise ValueError
        except ValueError:
            errors.append(f"{label} must be a number between 0 and 100.")
    return data, errors


def login_required(view):
    @wraps(view)
    def wrapped(*a, **kw):
        if "user_id" not in session:
            return redirect(url_for("login", next=request.path))
        return view(*a, **kw)
    return wrapped


@app.context_processor
def inject_globals():
    return {"low_att": LOW_ATTENDANCE}


# ------------------------------------------------------------------------ auth
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        with get_db() as db:
            u = db.execute("SELECT * FROM users WHERE username=?",
                           (request.form.get("username", "").strip(),)).fetchone()
        if u and check_password_hash(u["password_hash"], request.form.get("password", "")):
            session.clear()
            session.update(user_id=u["id"], name=u["name"], role=u["role"])
            nxt = request.args.get("next", "")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("dashboard"))
        flash("Invalid username or password.", "danger")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        f = request.form
        name, username, pw = f.get("name", "").strip(), f.get("username", "").strip(), f.get("password", "")
        role = f.get("role") if f.get("role") in ("teacher", "admin") else "teacher"
        if not name or not username:
            flash("Name and username are required.", "danger")
        elif len(pw) < 6:
            flash("Password must be at least 6 characters.", "danger")
        elif pw != f.get("confirm"):
            flash("Passwords do not match.", "danger")
        else:
            with get_db() as db:
                if db.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
                    flash("That username is already taken.", "danger")
                else:
                    db.execute("INSERT INTO users (name, username, password_hash, role) VALUES (?,?,?,?)",
                               (name, username, generate_password_hash(pw), role))
                    flash("Registration successful. Please log in.", "success")
                    return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# ------------------------------------------------------------------- dashboard
@app.route("/")
@login_required
def dashboard():
    with get_db() as db:
        rows = db.execute(STUDENT_SQL + " ORDER BY p.predicted_score ASC").fetchall()
    stats = {
        "total": len(rows),
        "good": sum(r["category"] in ("Excellent", "Good") for r in rows),
        "average": sum(r["category"] == "Average" for r in rows),
        "risk": sum(bool(r["at_risk"]) for r in rows),
    }
    at_risk = [r for r in rows if r["at_risk"]][:6]
    return render_template("dashboard.html", stats=stats, at_risk=at_risk)


# -------------------------------------------------------------------- students
@app.route("/students")
@login_required
def students():
    q, sem = request.args.get("q", "").strip(), request.args.get("semester", "")
    sql, args = STUDENT_SQL + " WHERE 1=1", []
    if q:
        sql += " AND (s.name LIKE ? OR s.usn LIKE ?)"
        args += [f"%{q}%", f"%{q}%"]
    if sem.isdigit():
        sql += " AND s.semester=?"
        args.append(int(sem))
    if request.args.get("low") == "1":
        sql += " AND s.attendance < ?"
        args.append(LOW_ATTENDANCE)
    with get_db() as db:
        rows = db.execute(sql + " ORDER BY s.name", args).fetchall()
    return render_template("students.html", rows=rows, q=q, sem=sem, low=request.args.get("low") == "1")


@app.route("/students/add", methods=["GET", "POST"])
@login_required
def add_student():
    if request.method == "POST":
        data, errors = parse_student(request.form)
        if not errors:
            with get_db() as db:
                if db.execute("SELECT 1 FROM students WHERE usn=?", (data["usn"],)).fetchone():
                    errors.append("A student with this USN already exists.")
                else:
                    cur = db.execute(
                        """INSERT INTO students (name, usn, department, semester, attendance,
                           internal_marks, assignment_score, previous_result) VALUES (?,?,?,?,?,?,?,?)""",
                        (data["name"], data["usn"], data["department"], data["semester"], data["attendance"],
                         data["internal_marks"], data["assignment_score"], data["previous_result"]))
                    save_prediction(db, cur.lastrowid, predict(data["attendance"], data["internal_marks"],
                                                               data["assignment_score"], data["previous_result"]))
                    flash("Student added and performance predicted.", "success")
                    return redirect(url_for("student_detail", sid=cur.lastrowid))
        for e in errors:
            flash(e, "danger")
        return render_template("student_form.html", s=request.form, edit=False)
    return render_template("student_form.html", s={}, edit=False)


@app.route("/students/<int:sid>/edit", methods=["GET", "POST"])
@login_required
def edit_student(sid):
    with get_db() as db:
        s = db.execute("SELECT * FROM students WHERE id=?", (sid,)).fetchone()
        if not s:
            abort(404)
        if request.method == "POST":
            data, errors = parse_student(request.form)
            if not errors and db.execute("SELECT 1 FROM students WHERE usn=? AND id!=?", (data["usn"], sid)).fetchone():
                errors.append("Another student already uses this USN.")
            if not errors:
                db.execute(
                    """UPDATE students SET name=?, usn=?, department=?, semester=?, attendance=?,
                       internal_marks=?, assignment_score=?, previous_result=? WHERE id=?""",
                    (data["name"], data["usn"], data["department"], data["semester"], data["attendance"],
                     data["internal_marks"], data["assignment_score"], data["previous_result"], sid))
                save_prediction(db, sid, predict(data["attendance"], data["internal_marks"],
                                                 data["assignment_score"], data["previous_result"]))
                flash("Student updated and prediction refreshed.", "success")
                return redirect(url_for("student_detail", sid=sid))
            for e in errors:
                flash(e, "danger")
            return render_template("student_form.html", s=request.form, edit=True, sid=sid)
    return render_template("student_form.html", s=dict(s), edit=True, sid=sid)


@app.route("/students/<int:sid>/delete", methods=["POST"])
@login_required
def delete_student(sid):
    with get_db() as db:
        db.execute("DELETE FROM students WHERE id=?", (sid,))
    flash("Student record deleted.", "info")
    return redirect(url_for("students"))


def load_student(sid):
    with get_db() as db:
        s = db.execute(STUDENT_SQL + " WHERE s.id=?", (sid,)).fetchone()
    if not s:
        abort(404)
    res = {"score": s["predicted_score"], "category": s["category"], "at_risk": bool(s["at_risk"])}
    tips = recommendations(s["attendance"], s["internal_marks"], s["assignment_score"], s["previous_result"], res)
    return s, res, tips


@app.route("/students/<int:sid>")
@login_required
def student_detail(sid):
    s, res, tips = load_student(sid)
    return render_template("student_detail.html", s=s, res=res, tips=tips)


@app.route("/students/<int:sid>/report.pdf")
@login_required
def report_pdf(sid):
    s, res, tips = load_student(sid)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=2 * cm, bottomMargin=2 * cm,
                            title=f"Performance Report - {s['name']}")
    st = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=st["Title"], textColor=colors.HexColor("#5b3cc4"))
    h2 = ParagraphStyle("h2", parent=st["Heading2"], textColor=colors.HexColor("#5b3cc4"))

    def table(data, widths):
        t = Table(data, colWidths=widths)
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c9d6f2")),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eaf2ff")),
            ("PADDING", (0, 0), (-1, -1), 6)]))
        return t

    story = [Paragraph("Student Performance Report", h),
             Paragraph("AI-Based Student Performance Prediction System", st["Normal"]), Spacer(1, 14),
             Paragraph("Student Information", h2),
             table([["Name", s["name"]], ["USN", s["usn"]], ["Department", s["department"]],
                    ["Semester", str(s["semester"])]], [5 * cm, 11 * cm]),
             Paragraph("Academic Details", h2),
             table([["Attendance", f"{s['attendance']:.1f}%"], ["Internal marks", f"{s['internal_marks']:.1f}"],
                    ["Assignment score", f"{s['assignment_score']:.1f}"],
                    ["Previous semester result", f"{s['previous_result']:.1f}"]], [5 * cm, 11 * cm]),
             Paragraph("Predicted Performance", h2),
             table([["Predicted final score", f"{res['score']:.1f} / 100"], ["Category", res["category"]],
                    ["Academic risk", "AT RISK" if res["at_risk"] else "Not at risk"]], [5 * cm, 11 * cm]),
             Paragraph("Suggestions for Improvement", h2)]
    story += [Paragraph(f"&bull; {t}", st["Normal"]) for t in tips]
    doc.build(story)
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True,
                     download_name=f"report_{s['usn']}.pdf")


# ------------------------------------------------------------------------- API
@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    d = request.get_json(silent=True) or {}
    try:
        vals = [float(d[k]) for k in ("attendance", "internal_marks", "assignment_score", "previous_result")]
        if any(not 0 <= v <= 100 for v in vals):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return jsonify(error="All four values must be numbers from 0 to 100."), 400
    res = predict(*vals)
    res["tips"] = recommendations(*vals, res)
    return jsonify(res)


@app.route("/api/analytics")
@login_required
def api_analytics():
    with get_db() as db:
        rows = db.execute(STUDENT_SQL + " ORDER BY s.name").fetchall()
    cats = {c: sum(r["category"] == c for r in rows) for c in ("Excellent", "Good", "Average", "Poor")}
    sems = {}
    for r in rows:
        sems.setdefault(r["semester"], []).append(r["predicted_score"])
    n = max(len(rows), 1)
    return jsonify(
        categories=cats,
        semesters={str(k): round(sum(v) / len(v), 1) for k, v in sorted(sems.items())},
        averages={k: round(sum(r[k] for r in rows) / n, 1) for k in
                  ("attendance", "internal_marks", "assignment_score", "previous_result", "predicted_score")},
        students=[{"name": r["name"], "usn": r["usn"], "attendance": r["attendance"],
                   "internal": r["internal_marks"], "score": r["predicted_score"],
                   "category": r["category"]} for r in rows])


@app.route("/analytics")
@login_required
def analytics():
    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as fh:
            metrics = json.load(fh)
    return render_template("analytics.html", m=metrics)


@app.errorhandler(404)
def not_found(_):
    return render_template("404.html"), 404


bootstrap()

if __name__ == "__main__":
    app.run(debug=True)
