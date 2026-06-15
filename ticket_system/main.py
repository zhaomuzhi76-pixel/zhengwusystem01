from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, String, DateTime
from sqlalchemy.orm import sessionmaker, Session, declarative_base
from datetime import datetime
import uuid

# 数据库配置
SQLALCHEMY_DATABASE_URL = "sqlite:///./tickets.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# 数据模型（增加 urgency 字段）
class Ticket(Base):
    __tablename__ = "tickets"
    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(String, unique=True, index=True, nullable=False)
    title = Column(String, index=True)
    description = Column(String)
    status = Column(String, default="pending")
    urgency = Column(String, default="normal")   # normal / high
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

Base.metadata.create_all(bind=engine)

# Pydantic 模型
class CreateTicketRequest(BaseModel):
    title: str
    description: str
    urgency: str = "normal"   # 可选，默认 normal

class UpdateTicketStatusRequest(BaseModel):
    status: str

class TicketResponse(BaseModel):
    ticket_id: str
    title: str
    description: str
    status: str
    urgency: str
    created_at: datetime
    updated_at: datetime

app = FastAPI(title="Ticket Dispatch API")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/tickets/create", response_model=TicketResponse)
async def create_ticket(ticket_req: CreateTicketRequest, db: Session = Depends(get_db)):
    new_ticket = Ticket(
        ticket_id=str(uuid.uuid4())[:8],
        title=ticket_req.title,
        description=ticket_req.description,
        status="pending",
        urgency=ticket_req.urgency
    )
    db.add(new_ticket)
    db.commit()
    db.refresh(new_ticket)
    return new_ticket

@app.get("/tickets/{ticket_id}", response_model=TicketResponse)
async def get_ticket(ticket_id: str, db: Session = Depends(get_db)):
    ticket = db.query(Ticket).filter(Ticket.ticket_id == ticket_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ticket

@app.put("/tickets/{ticket_id}/status")
async def update_ticket_status(ticket_id: str, req: UpdateTicketStatusRequest, db: Session = Depends(get_db)):
    ticket = db.query(Ticket).filter(Ticket.ticket_id == ticket_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    ticket.status = req.status
    db.commit()
    return {"message": f"Ticket {ticket_id} status updated to {req.status}"}

@app.get("/tickets/list", response_model=list[TicketResponse])
async def list_tickets(status: str = None, urgency: str = None, db: Session = Depends(get_db)):
    query = db.query(Ticket)
    if status:
        query = query.filter(Ticket.status == status)
    if urgency:
        query = query.filter(Ticket.urgency == urgency)
    tickets = query.all()
    return tickets

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=10010)
