#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

// -----------------------------------------------------------------------------
// Expression IR
// -----------------------------------------------------------------------------

struct Expr {
    virtual ~Expr() = default;
};

struct Number : public Expr {
    int value;

    explicit Number(int value)
        : value(value) {}
};

struct Var : public Expr {
    std::string name;

    explicit Var(std::string name)
        : name(std::move(name)) {}
};

struct Add : public Expr {
    Expr* lhs;
    Expr* rhs;

    Add(Expr* lhs, Expr* rhs)
        : lhs(lhs), rhs(rhs) {}
};

struct Multiply : public Expr {
    Expr* lhs;
    Expr* rhs;

    Multiply(Expr* lhs, Expr* rhs)
        : lhs(lhs), rhs(rhs) {}
};

struct Power : public Expr {
    Expr* base;
    Expr* exponent;

    Power(Expr* base, Expr* exponent)
        : base(base), exponent(exponent) {}
};

// -----------------------------------------------------------------------------
// Problem
// -----------------------------------------------------------------------------
//
// Implement factor().
//
// Given an expression tree representing a quadratic expression:
//
//     a*x^2 + b*x + c
//
// return a new expression tree representing its factored form:
//
//     (x - r0) * (x - r1)
//
// where:
//
//     r0 = (-b + sqrt(b*b - 4*a*c)) / (2*a)
//     r1 = (-b - sqrt(b*b - 4*a*c)) / (2*a)
//
// You may assume the expression has real rational roots.
//
// If the input expression is not a valid quadratic expression of the expected
// form, throw std::runtime_error.
//
// Notes:
//
// - The goal is not to evaluate the expression numerically.
// - The goal is to inspect the input expression tree and construct a new
//   expression tree representing the factored expression.
// - The returned expression should be encoded using the same IR classes above.
// - For example:
//
//     x^2 + 4x + 4
//
//   should become:
//
//     (x + 2) * (x + 2)
//
// - You may use dynamic_cast to inspect the concrete node types.
// - You may add helper functions if needed.
//
// -----------------------------------------------------------------------------

Expr* factor(Expr* eqn) {
    // TODO: implement this.
    //
    // Expected high-level behavior:
    //
    // 1. Validate that eqn represents a quadratic expression.
    // 2. Extract coefficients a, b, and c.
    // 3. Compute the two roots.
    // 4. Return a new expression tree representing the factored form.
    //
    // Example return shape:
    //
    //     return new Multiply(
    //         new Add(new Var("x"), new Number(...)),
    //         new Add(new Var("x"), new Number(...))
    //     );
    //
    throw std::runtime_error("not implemented");
}

// -----------------------------------------------------------------------------
// Optional display helper
// -----------------------------------------------------------------------------
//
// The original problem may or may not have included this. I am including it only
// so the examples below are easier to understand. This is not the solution to
// factor().

void printExpr(const Expr* expr) {
    if (auto number = dynamic_cast<const Number*>(expr)) {
        std::cout << number->value;
    } else if (auto var = dynamic_cast<const Var*>(expr)) {
        std::cout << var->name;
    } else if (auto add = dynamic_cast<const Add*>(expr)) {
        std::cout << "(";
        printExpr(add->lhs);
        std::cout << " + ";
        printExpr(add->rhs);
        std::cout << ")";
    } else if (auto multiply = dynamic_cast<const Multiply*>(expr)) {
        std::cout << "(";
        printExpr(multiply->lhs);
        std::cout << " * ";
        printExpr(multiply->rhs);
        std::cout << ")";
    } else if (auto power = dynamic_cast<const Power*>(expr)) {
        std::cout << "(";
        printExpr(power->base);
        std::cout << "^";
        printExpr(power->exponent);
        std::cout << ")";
    } else {
        std::cout << "<unknown>";
    }
}

// -----------------------------------------------------------------------------
// Example inputs
// -----------------------------------------------------------------------------

int main() {
    // Represents:
    //
    //     x^2 + 4x + 4
    //
    // Expected factored form:
    //
    //     (x + 2) * (x + 2)

    Expr* eqn1 =
        new Add(
            new Power(
                new Var("x"),
                new Number(2)
            ),
            new Add(
                new Multiply(
                    new Number(4),
                    new Var("x")
                ),
                new Number(4)
            )
        );

    // Represents:
    //
    //     5x^2 - 9x - 2
    //
    // Expected factored form:
    //
    //     (5x + 1) * (x - 2)
    //
    // Or equivalently, depending on representation:
    //
    //     (x - r0) * (x - r1)

    Expr* eqn2 =
        new Add(
            new Multiply(
                new Number(5),
                new Power(
                    new Var("x"),
                    new Number(2)
                )
            ),
            new Add(
                new Multiply(
                    new Number(-9),
                    new Var("x")
                ),
                new Number(-2)
            )
        );

    // Represents invalid input:
    //
    //     x + 4
    //
    // factor() should throw std::runtime_error.

    Expr* invalid =
        new Add(
            new Var("x"),
            new Number(4)
        );

    // Example usage:
    //
    // Expr* result1 = factor(eqn1);
    // printExpr(result1);
    // std::cout << std::endl;
    //
    // Expr* result2 = factor(eqn2);
    // printExpr(result2);
    // std::cout << std::endl;
    //
    // Expr* result3 = factor(invalid); // should throw

    return 0;
}