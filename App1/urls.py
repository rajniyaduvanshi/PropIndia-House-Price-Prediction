from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('login/', views.login, name='login'),
    path('register/', views.register, name='register'),
    path('user_home/', views.user_home, name='user_home'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('predict/', views.predict, name='predict'),
    path('area_dashboard/', views.area_dashboard, name='area_dashboard'),
    path('logout/', views.logout_view, name='logout'),
    path('house/', views.house, name='house'),
    path('explore/', views.explore, name='explore'),

    
]
