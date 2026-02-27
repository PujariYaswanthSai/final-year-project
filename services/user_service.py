"""
TalentSelect Pro: User Service
Final Year Engineering Project
"""

from database.models import db, User
from datetime import datetime
import os


class UserService:
    """Service layer for user management operations."""
    
    @staticmethod
    def create_user(username, email, password, role='viewer'):
        """
        Create new user.
        
        Args:
            username (str): Username
            email (str): Email address
            password (str): Password
            role (str): User role
            
        Returns:
            User: Created user object
        """
        # Check if user already exists
        if User.query.filter_by(username=username).first():
            raise ValueError("Username already exists")
        
        if User.query.filter_by(email=email).first():
            raise ValueError("Email already exists")
        
        # Validate role
        valid_roles = ['admin', 'hr_manager', 'viewer']
        if role not in valid_roles:
            raise ValueError(f"Invalid role. Must be one of: {', '.join(valid_roles)}")
        
        # Create user
        user = User(username=username, email=email, role=role)
        user.set_password(password)
        
        db.session.add(user)
        db.session.commit()
        
        return user
    
    @staticmethod
    def authenticate(username, password):
        """
        Authenticate user credentials.
        
        Args:
            username (str): Username
            password (str): Password
            
        Returns:
            User: User object if authenticated, None otherwise
        """
        user = User.query.filter_by(username=username).first()
        
        if user and user.is_active and user.check_password(password):
            # Update last login
            user.last_login = datetime.utcnow()
            db.session.commit()
            return user
        
        return None
    
    @staticmethod
    def get_user_by_id(user_id):
        """Get user by ID."""
        return User.query.get(user_id)
    
    @staticmethod
    def get_all_users():
        """Get all users."""
        return User.query.all()
    
    @staticmethod
    def update_user(user_id, **kwargs):
        """
        Update user information.
        
        Args:
            user_id (int): User ID
            **kwargs: Fields to update
            
        Returns:
            User: Updated user object
        """
        user = User.query.get(user_id)
        if not user:
            raise ValueError("User not found")
        
        # Update allowed fields
        allowed_fields = ['email', 'role', 'is_active']
        for field in allowed_fields:
            if field in kwargs:
                setattr(user, field, kwargs[field])
        
        # Handle password separately
        if 'password' in kwargs:
            user.set_password(kwargs['password'])
        
        db.session.commit()
        return user
    
    @staticmethod
    def delete_user(user_id):
        """Delete user."""
        user = User.query.get(user_id)
        if not user:
            raise ValueError("User not found")
        
        db.session.delete(user)
        db.session.commit()
    
    @staticmethod
    def create_default_admin():
        """Create default admin user if not exists."""
        admin = User.query.filter_by(username='admin').first()
        
        if not admin:
            admin_email = os.getenv('ADMIN_EMAIL', 'admin@talentselect.com')
            admin_password = os.getenv('ADMIN_PASSWORD', 'admin123')
            
            admin = User(
                username='admin',
                email=admin_email,
                role='admin'
            )
            admin.set_password(admin_password)
            
            db.session.add(admin)
            db.session.commit()
            
            print("Default admin user created.")
            print(f"Username: admin")
            print(f"Password: {admin_password}")
