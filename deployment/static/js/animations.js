// animations.js - Animation utilities for PneumoDetect

// Fade in elements on scroll
function fadeInOnScroll() {
    const elements = document.querySelectorAll('.fade-in-on-scroll');
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('fade-in');
            }
        });
    }, { threshold: 0.1 });
    elements.forEach(el => observer.observe(el));
}

// Slide up animation
function slideUpOnScroll() {
    const elements = document.querySelectorAll('.slide-up-on-scroll');
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('slide-up');
            }
        });
    }, { threshold: 0.1 });
    elements.forEach(el => observer.observe(el));
}

// Utility to trigger all animations
function initializeAnimations() {
    fadeInOnScroll();
    slideUpOnScroll();
}

document.addEventListener('DOMContentLoaded', initializeAnimations);

// CSS classes expected: .fade-in-on-scroll, .fade-in, .slide-up-on-scroll, .slide-up
// Add your own animation classes in CSS for custom effects.
