"""
Authentication router — signup, login, profile.
"""
from fastapi import APIRouter, HTTPException, status, Depends
from bson import ObjectId
from database import get_db
from schemas.api import SignupRequest, LoginRequest, TokenResponse, UserResponse, MessageResponse
from middleware.auth import hash_password, verify_password, create_access_token, get_current_user

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/signup", response_model=TokenResponse, status_code=201)
async def signup(req: SignupRequest):
    db = get_db()

    # Check duplicate email
    if await db.users.find_one({"email": req.email}):
        raise HTTPException(status_code=409, detail="Email already registered")

    # Create user
    user_doc = {
        "email": req.email,
        "hashed_password": hash_password(req.password),
        "display_name": req.display_name,
        "preferences": {},
        "is_active": True,
    }
    result = await db.users.insert_one(user_doc)
    user_id = str(result.inserted_id)

    token = create_access_token(user_id, req.email)
    return TokenResponse(
        access_token=token,
        user=UserResponse(id=user_id, email=req.email, display_name=req.display_name),
    )


@router.post("/login", response_model=TokenResponse)
async def login(req: LoginRequest):
    db = get_db()
    user = await db.users.find_one({"email": req.email})
    if not user or not verify_password(req.password, user["hashed_password"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    user_id = str(user["_id"])
    token = create_access_token(user_id, req.email)
    return TokenResponse(
        access_token=token,
        user=UserResponse(
            id=user_id,
            email=user["email"],
            display_name=user["display_name"],
            avatar_url=user.get("avatar_url"),
            preferences=user.get("preferences", {}),
        ),
    )


@router.get("/me", response_model=UserResponse)
async def get_me(current_user: dict = Depends(get_current_user)):
    db = get_db()
    user = await db.users.find_one({"_id": ObjectId(current_user["sub"])})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return UserResponse(
        id=str(user["_id"]),
        email=user["email"],
        display_name=user["display_name"],
        avatar_url=user.get("avatar_url"),
        preferences=user.get("preferences", {}),
    )


@router.patch("/preferences", response_model=MessageResponse)
async def update_preferences(preferences: dict, current_user: dict = Depends(get_current_user)):
    db = get_db()
    await db.users.update_one(
        {"_id": ObjectId(current_user["sub"])},
        {"$set": {"preferences": preferences}},
    )
    return MessageResponse(message="Preferences updated")