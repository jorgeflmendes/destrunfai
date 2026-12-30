#include "freesueca/monte_carlo_strategy.hpp"
#include <algorithm>
#include <iostream>
#include <sstream>
#include <string_view>

using namespace freesueca;

constexpr std::string_view ranks = "23456QJK7A";
constexpr std::string_view suits = "HDCS";

Card read_card(std::istream& input) {
    char rank, suit;
    input >> rank >> suit;
    return {Suit(suits.find(suit)), Rank(ranks.find(rank))};
}

int main() {
    PlayerDecisionContext ctx{0, {}, {}, Suit::Clubs, Trick(Suit::Clubs), {}};
    std::string line, command;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        input >> command;
        if (command == "HELLO") {
            std::cout << "READY freesueca" << std::endl;
        } else if (command == "NEW") {
            std::string id;
            PlayerId seat, owner, leader;
            input >> id >> seat;
            auto trump = read_card(input).suit();
            input >> owner >> leader;
            ctx = {seat, {}, {}, trump, Trick(trump), {}};
            for (int i = 0; i < 10; ++i)
                ctx.hand.push_back(read_card(input));
        } else if (command == "PLAY") {
            PlayerId seat;
            input >> seat;
            auto card = read_card(input);
            if (seat == ctx.player_id)
                std::erase(ctx.hand, card);
            auto& trick = ctx.current_trick;
            trick.play_card(seat, card);
            if (trick.is_complete()) {
                auto& score = trick.winning_player() % 2 == ctx.player_id % 2
                    ? ctx.our_team_points : ctx.opposing_team_points;
                score += trick.points();
                ctx.trick_history.push_back(trick);
                trick = Trick(ctx.trump_suit);
            }
        } else if (command == "GO") {
            unsigned samples = 250, ms;
            input >> ms;
            for (std::string arg; input >> arg;)
                if (arg.starts_with("iters=") || arg.starts_with("worlds="))
                    samples = std::min(samples, unsigned(std::stoul(arg.substr(arg.find('=') + 1))));

            auto& legal = ctx.legal_card_indices;
            legal.clear();
            const auto& trick = ctx.current_trick;
            for (size_t i = 0; i < ctx.hand.size(); ++i)
                if (!trick.card_count() || ctx.hand[i].suit() == trick.lead_suit())
                    legal.push_back(i);
            if (legal.empty())
                for (size_t i = 0; i < ctx.hand.size(); ++i)
                    legal.push_back(i);
            auto index = legal.size() == 1 ? legal.front() : MonteCarloStrategy(samples).choose_card(ctx);
            auto card = ctx.hand.at(index);
            std::cout << "MOVE " << ranks[int(card.rank())] << suits[int(card.suit())] << std::endl;
        } else if (command == "QUIT") {
            break;
        }
    }
}
